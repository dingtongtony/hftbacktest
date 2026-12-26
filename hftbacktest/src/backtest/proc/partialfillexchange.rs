use std::{
    cell::RefCell,
    cmp::Ordering,
    collections::{HashMap, HashSet},
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering as AtomicOrd},
};

// --- Fill-path instrumentation (process-global) ------------------------------------------
// Counts/volumes of exchange fills split by the branch that produced them:
//   EQUAL = trade printed AT our price (queue-model-gated, the same-price case),
//   CROSS = trade printed strictly THROUGH our price (marketable, budget-capped),
//   BEST  = best price moved through our resting order via a depth update (book cross).
// Volumes are stored as qty*1000 fixed-point. Read+reset via pf_take_stats().
pub static PF_EQUAL_N: AtomicU64 = AtomicU64::new(0);
pub static PF_EQUAL_Q: AtomicU64 = AtomicU64::new(0);
pub static PF_CROSS_N: AtomicU64 = AtomicU64::new(0);
pub static PF_CROSS_Q: AtomicU64 = AtomicU64::new(0);
pub static PF_BEST_N: AtomicU64 = AtomicU64::new(0);
pub static PF_BEST_Q: AtomicU64 = AtomicU64::new(0);
// For orders that fill via the EQUAL (same-price/queue) path: the USD amount that was
// queued AHEAD of us when the order was placed (front_q at placement = visible level qty
// * price), summed and counted ONCE per order (on its first EQUAL fill). avg = USD/N.
pub static PF_EQ_FRONT_USD_CENTS: AtomicU64 = AtomicU64::new(0);
pub static PF_EQ_FRONT_N: AtomicU64 = AtomicU64::new(0);

#[inline]
fn pf_record(n: &AtomicU64, q: &AtomicU64, qty: f64) {
    n.fetch_add(1, AtomicOrd::Relaxed);
    q.fetch_add((qty * 1000.0) as u64, AtomicOrd::Relaxed);
}

/// Read and reset the fill-path counters:
/// `[equal_n, equal_q*1000, cross_n, cross_q*1000, best_n, best_q*1000,
///   eq_front_usd*100, eq_front_n]`.
pub fn pf_take_stats() -> [u64; 8] {
    [
        PF_EQUAL_N.swap(0, AtomicOrd::Relaxed),
        PF_EQUAL_Q.swap(0, AtomicOrd::Relaxed),
        PF_CROSS_N.swap(0, AtomicOrd::Relaxed),
        PF_CROSS_Q.swap(0, AtomicOrd::Relaxed),
        PF_BEST_N.swap(0, AtomicOrd::Relaxed),
        PF_BEST_Q.swap(0, AtomicOrd::Relaxed),
        PF_EQ_FRONT_USD_CENTS.swap(0, AtomicOrd::Relaxed),
        PF_EQ_FRONT_N.swap(0, AtomicOrd::Relaxed),
    ]
}

use crate::{
    backtest::{
        BacktestError,
        assettype::AssetType,
        models::{FeeModel, LatencyModel, QueueModel},
        order::ExchToLocal,
        proc::Processor,
        state::State,
    },
    depth::{INVALID_MAX, INVALID_MIN, L2MarketDepth, MarketDepth},
    prelude::OrdType,
    types::{
        EXCH_ASK_DEPTH_CLEAR_EVENT,
        EXCH_ASK_DEPTH_EVENT,
        EXCH_ASK_DEPTH_SNAPSHOT_EVENT,
        EXCH_BID_DEPTH_CLEAR_EVENT,
        EXCH_BID_DEPTH_EVENT,
        EXCH_BID_DEPTH_SNAPSHOT_EVENT,
        EXCH_BUY_TRADE_EVENT,
        EXCH_DEPTH_CLEAR_EVENT,
        EXCH_EVENT,
        EXCH_SELL_TRADE_EVENT,
        Event,
        Order,
        OrderId,
        Side,
        Status,
        TimeInForce,
    },
};

/// The exchange model with partial fills.
///
/// * Support order types: [OrdType::Limit](crate::types::OrdType::Limit)
/// * Support time-in-force: [`TimeInForce::GTC`], [`TimeInForce::FOK`], [`TimeInForce::IOC`],
///   [`TimeInForce::GTX`]
///
/// **Conditions for Full Execution**
/// Buy order in the order book
///
/// - Your order price >= the best ask price
/// - Your order price > sell trade price
///
/// Sell order in the order book
///
/// - Your order price <= the best bid price
/// - Your order price < buy trade price
///
/// **Conditions for Partial Execution**
/// Buy order in the order book
///
/// - Filled by (remaining) sell trade quantity: your order is at the front of the queue && your
///   order price == sell trade price
///
/// Sell order in the order book
///
/// - Filled by (remaining) buy trade quantity: your order is at the front of the queue && your
///   order price == buy trade price
///
/// **Liquidity-Taking Order**
/// Liquidity-taking orders will be executed based on the quantity of the order book, even though
/// the best price and quantity do not change due to your execution. Be aware that this may cause
/// unrealistic fill simulations if you attempt to execute a large quantity.
///
/// **Taker liquidity consumption (optional, off by default)**
/// A replayed book never shows what our own taker orders removed from it, so by default every
/// taker order can take the same displayed quantity again. With `consume_liquidity` on, each
/// price level keeps a tally of what our takers already took there and a walk can take only
/// `displayed - tally`:
///
/// - a feed update that lowers the displayed quantity below the tally caps the tally (others
///   took or pulled the rest; we cannot have taken more than is shown);
/// - a feed update that empties the level, or creates it anew, drops the tally (what shows up
///   afterwards is new liquidity);
/// - quantity the feed adds to a level is new liquidity and is fully available;
/// - with `recovery_half_life > 0` (nanoseconds) the tally also decays exponentially in time,
///   modelling resting liquidity being refilled; `0` means it never recovers on its own;
/// - refills measured on real books come at two speeds (part of a taken level is re-quoted
///   within a second, the rest takes much longer), so a share `fast_share` of every taken
///   quantity can decay with its own, shorter `fast_half_life` instead;
/// - depth-clear events and the snapshot rows that follow them are feed resyncs, not market
///   activity, and never drop a tally.
///
/// With consumption on, a marketable GTC order takes what is takeable up to its limit and the
/// rest expires (as an IOC would): the remainder cannot rest in a book it would have changed.
/// Only the exchange side is adjusted; the local depth the strategy reads is still the replayed
/// feed.
///
/// **Book-cross fill cap (optional, off by default)**
/// By default a resting order is filled in full, whatever its size, as soon as the opposite best
/// price of the replayed book reaches or passes its price ("Your order price <= the best bid
/// price" above). That is right for an order that really was in the recorded book, and too
/// generous for one that was not: nobody traded its quantity, so the replay hands out volume
/// the market never had, the more the larger the order. With `cross_fill` set the book alone
/// no longer fills an order in full:
///
/// - `CROSS_FILL_DISPLAYED`: quantity the feed adds on the opposite side at or through our
///   price would have met our order first, so that quantity, and no more, fills it (best price
///   first when several of our orders are reached). Snapshot rows restate a book after a feed
///   resync and add nothing. This is still an upper bound: a passive quote that moves through
///   our price would in fact have been placed behind it.
/// - `CROSS_FILL_TRADES`: the book fills nothing; only trades do.
///
/// In both modes trades fill as before: a print through our price hands us its quantity, a
/// print at our price what is left of it after the queue ahead, and once the level has traded
/// out nothing is ahead of us any more.
///
/// **General Comment**
/// Simulating partial fills accurately can be challenging, as they may indicate potential market
/// impact. The rule of thumb is to ensure that your backtesting results align with your live
/// results.
/// (more comment will be added...)
///
pub struct PartialFillExchange<AT, LM, QM, MD, FM>
where
    AT: AssetType,
    LM: LatencyModel,
    QM: QueueModel<MD>,
    MD: MarketDepth,
    FM: FeeModel,
{
    // key: order_id, value: Order
    orders: Rc<RefCell<HashMap<OrderId, Order>>>,
    // key: order's price tick, value: order_ids
    buy_orders: HashMap<i64, HashSet<OrderId>>,
    sell_orders: HashMap<i64, HashSet<OrderId>>,

    order_e2l: ExchToLocal<LM>,

    depth: MD,
    state: State<AT, FM>,
    queue_model: QM,

    filled_orders: Vec<OrderId>,
    // instrumentation: order_id -> USD queued ahead of us at placement (front_q * price)
    front_usd: HashMap<OrderId, f64>,

    // Taker liquidity consumption: per price tick, what our own taker orders took from the
    // displayed quantity (see the type-level docs).
    consume_liquidity: bool,
    recovery_half_life: i64,
    fast_share: f64,
    fast_half_life: i64,
    taken_ask: HashMap<i64, Taken>,
    taken_bid: HashMap<i64, Taken>,

    // Book-cross fill cap (see the type-level docs): one of the `CROSS_FILL_*` values.
    cross_fill: u8,
}

/// The book moving to or through the price of a resting order fills it in full (stock).
pub const CROSS_FILL_ALL: u8 = 0;
/// It fills at most the quantity the feed adds on the opposite side at or through the price.
pub const CROSS_FILL_DISPLAYED: u8 = 1;
/// It fills nothing; only trades fill a resting order.
pub const CROSS_FILL_TRADES: u8 = 2;

/// Quantity our taker orders took at one price level, and when it was last brought up to date.
/// `slow` recovers with `recovery_half_life` (or never), `fast` with `fast_half_life`.
#[derive(Clone, Copy)]
struct Taken {
    slow: f64,
    fast: f64,
    timestamp: i64,
}

impl Taken {
    fn qty(&self) -> f64 {
        self.slow + self.fast
    }
}

impl<AT, LM, QM, MD, FM> PartialFillExchange<AT, LM, QM, MD, FM>
where
    AT: AssetType,
    LM: LatencyModel,
    QM: QueueModel<MD>,
    MD: MarketDepth,
    FM: FeeModel,
{
    /// Constructs an instance of `PartialFillExchange`.
    ///
    /// `consume_liquidity` turns on the taker liquidity consumption described in the type-level
    /// docs; `recovery_half_life` (nanoseconds, `0` = no recovery in time), `fast_share`
    /// (`0..=1`) and `fast_half_life` (nanoseconds) only matter then. `fast_share` is ignored
    /// unless `fast_half_life > 0`. `cross_fill` is one of the `CROSS_FILL_*` values (anything
    /// else counts as `CROSS_FILL_ALL`). `(false, 0, 0.0, 0, CROSS_FILL_ALL)` is the stock
    /// behaviour.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        depth: MD,
        state: State<AT, FM>,
        queue_model: QM,
        order_e2l: ExchToLocal<LM>,
        consume_liquidity: bool,
        recovery_half_life: i64,
        fast_share: f64,
        fast_half_life: i64,
        cross_fill: u8,
    ) -> Self {
        let fast_share = if fast_half_life > 0 && fast_share.is_finite() {
            fast_share.clamp(0.0, 1.0)
        } else {
            0.0
        };
        Self {
            orders: Default::default(),
            buy_orders: Default::default(),
            sell_orders: Default::default(),
            order_e2l,
            depth,
            state,
            queue_model,
            filled_orders: Default::default(),
            front_usd: Default::default(),
            consume_liquidity,
            recovery_half_life: recovery_half_life.max(0),
            fast_share,
            fast_half_life: fast_half_life.max(0),
            taken_ask: Default::default(),
            taken_bid: Default::default(),
            cross_fill: if cross_fill == CROSS_FILL_DISPLAYED || cross_fill == CROSS_FILL_TRADES {
                cross_fill
            } else {
                CROSS_FILL_ALL
            },
        }
    }

    /// Quantity a taker order arriving at `timestamp` can take at `price_tick` on the ask
    /// (`ask == true`) or bid side: the displayed quantity less what our own takers already
    /// took there, to the nearest whole lot.
    fn takeable(&mut self, ask: bool, price_tick: i64, timestamp: i64) -> f64 {
        let shown = if ask {
            self.depth.ask_qty_at_tick(price_tick)
        } else {
            self.depth.bid_qty_at_tick(price_tick)
        };
        if !self.consume_liquidity {
            return shown;
        }
        let half_life = self.recovery_half_life;
        let fast_half_life = self.fast_half_life;
        let lot_size = self.depth.lot_size();
        let taken = if ask {
            &mut self.taken_ask
        } else {
            &mut self.taken_bid
        };
        let Some(entry) = taken.get_mut(&price_tick) else {
            return shown;
        };
        if timestamp > entry.timestamp {
            let elapsed = (timestamp - entry.timestamp) as f64;
            if half_life > 0 {
                entry.slow *= 0.5f64.powf(elapsed / half_life as f64);
            }
            if fast_half_life > 0 && entry.fast > 0.0 {
                entry.fast *= 0.5f64.powf(elapsed / fast_half_life as f64);
            }
            if half_life > 0 || fast_half_life > 0 {
                entry.timestamp = timestamp;
            }
        }
        let taken_qty = entry.qty();
        if taken_qty < 0.5 * lot_size {
            // Less than half a lot left: the level has recovered. A decaying tally never
            // reaches zero by itself and would otherwise hold back one lot for good.
            taken.remove(&price_tick);
            return shown;
        }
        // Whole lots only, to the nearest lot: a decayed tally is not a multiple of the lot,
        // and rounding down would hold back up to one lot more than was taken.
        let lots = ((shown - taken_qty) / lot_size).round();
        lots.max(0.0) * lot_size
    }

    /// Records that a taker order took `qty` at `price_tick`.
    fn take(&mut self, ask: bool, price_tick: i64, qty: f64, timestamp: i64) {
        if !self.consume_liquidity || qty <= 0.0 {
            return;
        }
        let taken = if ask {
            &mut self.taken_ask
        } else {
            &mut self.taken_bid
        };
        // `takeable` has just brought an existing entry up to `timestamp`.
        let fast = qty * self.fast_share;
        let entry = taken.entry(price_tick).or_insert(Taken {
            slow: 0.0,
            fast: 0.0,
            timestamp,
        });
        entry.slow += qty - fast;
        entry.fast += fast;
        entry.timestamp = timestamp;
    }

    /// Reconciles the tally at `price_tick` with a feed update of that level.
    fn on_feed_qty(&mut self, ask: bool, price_tick: i64, prev_qty: f64, new_qty: f64, snapshot: bool) {
        let taken = if ask {
            &mut self.taken_ask
        } else {
            &mut self.taken_bid
        };
        if taken.is_empty() {
            return;
        }
        if let Some(entry) = taken.get_mut(&price_tick) {
            // A snapshot row re-states a level after a feed resync; it is not a fresh level.
            if new_qty <= 0.0 || (prev_qty <= 0.0 && !snapshot) {
                taken.remove(&price_tick);
            } else if entry.qty() > new_qty {
                if entry.fast > 0.0 {
                    // Keep the two parts in proportion.
                    let scale = new_qty / entry.qty();
                    entry.slow *= scale;
                    entry.fast *= scale;
                } else {
                    entry.slow = new_qty;
                }
            }
        }
    }

    fn check_if_sell_filled(
        &mut self,
        order: &mut Order,
        price_tick: i64,
        remaining: &mut f64,
        timestamp: i64,
    ) -> Result<(), BacktestError> {
        match order.price_tick.cmp(&price_tick) {
            Ordering::Greater => {}
            Ordering::Less => {
                // Trade printed strictly through our price. We are marketable here, but can
                // fill at most the quantity that ACTUALLY traded (the shared `remaining`
                // budget for this print) -- a small print must NOT fill the whole resting
                // order, and the budget is consumed in price priority across orders.
                let exec_qty = order.leaves_qty.min(*remaining);
                if exec_qty > 0.0 {
                    *remaining -= exec_qty;
                    pf_record(&PF_CROSS_N, &PF_CROSS_Q, exec_qty);
                    self.fill::<true>(order, timestamp, true, order.price_tick, exec_qty)?;
                    // Schedule removal off the AUTHORITATIVE lot-rounded status fill() sets,
                    // not exec_qty>=leaves: a sub-lot budget cap can leave exec_qty just under
                    // leaves yet round the remainder to zero (-> Filled). The old exact check
                    // missed that, leaving a Filled order resting -> the next trade re-fills it
                    // -> InvalidOrderStatus (elapse ret 14, run halts mid-day).
                    if order.status == Status::Filled {
                        self.filled_orders.push(order.order_id);
                    }
                    return Ok(());
                }
            }
            Ordering::Equal => {
                // Updates the order's queue position using the qty still available.
                self.queue_model.trade(order, *remaining, &self.depth);
                let filled_qty = self.queue_model.is_filled(order, &self.depth);
                if filled_qty > 0.0 {
                    // q_ahead is negative since is_filled is true and its value represents the
                    // executable quantity of this order after execution in the queue ahead of this
                    // order. Still cap by the remaining traded budget.
                    let exec_qty = filled_qty.min(order.leaves_qty).min(*remaining);
                    if exec_qty > 0.0 {
                        *remaining -= exec_qty;
                        pf_record(&PF_EQUAL_N, &PF_EQUAL_Q, exec_qty);
                        if let Some(u) = self.front_usd.remove(&order.order_id) {
                            PF_EQ_FRONT_USD_CENTS.fetch_add((u * 100.0) as u64, AtomicOrd::Relaxed);
                            PF_EQ_FRONT_N.fetch_add(1, AtomicOrd::Relaxed);
                        }
                        self.fill::<true>(order, timestamp, true, order.price_tick, exec_qty)?;
                        // Schedule removal off fill()'s authoritative lot-rounded status (see
                        // the cross-branch note): a sub-lot remainder rounds to Filled even when
                        // exec_qty < leaves, and an unremoved Filled order halts the next trade.
                        if order.status == Status::Filled {
                            self.filled_orders.push(order.order_id);
                        }
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn check_if_buy_filled(
        &mut self,
        order: &mut Order,
        price_tick: i64,
        remaining: &mut f64,
        timestamp: i64,
    ) -> Result<(), BacktestError> {
        match order.price_tick.cmp(&price_tick) {
            Ordering::Greater => {
                // Trade printed strictly through our price: fill at most the qty that
                // actually traded (shared `remaining` budget, price priority), not the
                // whole resting order.
                let exec_qty = order.leaves_qty.min(*remaining);
                if exec_qty > 0.0 {
                    *remaining -= exec_qty;
                    pf_record(&PF_CROSS_N, &PF_CROSS_Q, exec_qty);
                    self.fill::<true>(order, timestamp, true, order.price_tick, exec_qty)?;
                    // Schedule removal off the AUTHORITATIVE lot-rounded status fill() sets,
                    // not exec_qty>=leaves: a sub-lot budget cap can leave exec_qty just under
                    // leaves yet round the remainder to zero (-> Filled). The old exact check
                    // missed that, leaving a Filled order resting -> the next trade re-fills it
                    // -> InvalidOrderStatus (elapse ret 14, run halts mid-day).
                    if order.status == Status::Filled {
                        self.filled_orders.push(order.order_id);
                    }
                    return Ok(());
                }
            }
            Ordering::Less => {}
            Ordering::Equal => {
                // Updates the order's queue position using the qty still available.
                self.queue_model.trade(order, *remaining, &self.depth);
                let filled_qty = self.queue_model.is_filled(order, &self.depth);
                if filled_qty > 0.0 {
                    // q_ahead is negative since is_filled is true and its value represents the
                    // executable quantity of this order after execution in the queue ahead of this
                    // order. Still cap by the remaining traded budget.
                    let exec_qty = filled_qty.min(order.leaves_qty).min(*remaining);
                    if exec_qty > 0.0 {
                        *remaining -= exec_qty;
                        pf_record(&PF_EQUAL_N, &PF_EQUAL_Q, exec_qty);
                        if let Some(u) = self.front_usd.remove(&order.order_id) {
                            PF_EQ_FRONT_USD_CENTS.fetch_add((u * 100.0) as u64, AtomicOrd::Relaxed);
                            PF_EQ_FRONT_N.fetch_add(1, AtomicOrd::Relaxed);
                        }
                        self.fill::<true>(order, timestamp, true, order.price_tick, exec_qty)?;
                        // Schedule removal off fill()'s authoritative lot-rounded status (see
                        // the cross-branch note): a sub-lot remainder rounds to Filled even when
                        // exec_qty < leaves, and an unremoved Filled order halts the next trade.
                        if order.status == Status::Filled {
                            self.filled_orders.push(order.order_id);
                        }
                        return Ok(());
                    }
                }
            }
        }
        Ok(())
    }

    fn fill<const MAKE_RESPONSE: bool>(
        &mut self,
        order: &mut Order,
        timestamp: i64,
        maker: bool,
        exec_price_tick: i64,
        exec_qty: f64,
    ) -> Result<(), BacktestError> {
        if order.status == Status::Expired
            || order.status == Status::Canceled
            || order.status == Status::Filled
        {
            return Err(BacktestError::InvalidOrderStatus);
        }

        order.maker = maker;
        if maker {
            order.exec_price_tick = order.price_tick;
        } else {
            order.exec_price_tick = exec_price_tick;
        }

        order.exec_qty = exec_qty;
        order.leaves_qty -= exec_qty;
        if (order.leaves_qty / self.depth.lot_size()).round() > 0f64 {
            order.status = Status::PartiallyFilled;
        } else {
            order.status = Status::Filled;
        }
        order.exch_timestamp = timestamp;

        self.state.apply_fill(order);

        if MAKE_RESPONSE {
            self.order_e2l.respond(order.clone());
        }
        Ok(())
    }

    fn remove_filled_orders(&mut self) {
        if !self.filled_orders.is_empty() {
            let mut orders = self.orders.borrow_mut();
            for order_id in self.filled_orders.drain(..) {
                // Defensive: an order may already be gone (e.g. removed by a prior
                // path); skip rather than panic on unwrap (would crash the process).
                let order = match orders.remove(&order_id) {
                    Some(o) => o,
                    None => continue,
                };
                self.front_usd.remove(&order_id);
                if order.side == Side::Buy {
                    self.buy_orders
                        .get_mut(&order.price_tick)
                        .unwrap()
                        .remove(&order_id);
                } else {
                    self.sell_orders
                        .get_mut(&order.price_tick)
                        .unwrap()
                        .remove(&order_id);
                }
            }
        }
    }

    fn on_bid_qty_chg(&mut self, price_tick: i64, prev_qty: f64, new_qty: f64) {
        let orders = self.orders.clone();
        if let Some(order_ids) = self.buy_orders.get(&price_tick) {
            for order_id in order_ids.iter() {
                let mut orders_borrowed = orders.borrow_mut();
                let order = orders_borrowed.get_mut(order_id).unwrap();
                self.queue_model
                    .depth(order, prev_qty, new_qty, &self.depth);
            }
        }
    }

    fn on_ask_qty_chg(&mut self, price_tick: i64, prev_qty: f64, new_qty: f64) {
        let orders = self.orders.clone();
        if let Some(order_ids) = self.sell_orders.get(&price_tick) {
            for order_id in order_ids.iter() {
                let mut orders_borrowed = orders.borrow_mut();
                let order = orders_borrowed.get_mut(order_id).unwrap();
                self.queue_model
                    .depth(order, prev_qty, new_qty, &self.depth);
            }
        }
    }

    fn on_best_bid_update(
        &mut self,
        prev_best_tick: i64,
        new_best_tick: i64,
        timestamp: i64,
    ) -> Result<(), BacktestError> {
        // If the best has been significantly updated compared to the previous best, it would be
        // better to iterate orders dict instead of order price ladder.
        {
            let orders = self.orders.clone();
            let mut orders_borrowed = orders.borrow_mut();
            if prev_best_tick == INVALID_MIN
                || (orders_borrowed.len() as i64) < new_best_tick - prev_best_tick
            {
                for (_, order) in orders_borrowed.iter_mut() {
                    if order.side == Side::Sell && order.price_tick <= new_best_tick {
                        self.filled_orders.push(order.order_id);
                        pf_record(&PF_BEST_N, &PF_BEST_Q, order.leaves_qty);
                        self.fill::<true>(
                            order,
                            timestamp,
                            true,
                            order.price_tick,
                            order.leaves_qty,
                        )?;
                    }
                }
            } else {
                for t in (prev_best_tick + 1)..=new_best_tick {
                    if let Some(order_ids) = self.sell_orders.get(&t) {
                        for order_id in order_ids.clone().iter() {
                            self.filled_orders.push(*order_id);
                            let order = orders_borrowed.get_mut(order_id).unwrap();
                            pf_record(&PF_BEST_N, &PF_BEST_Q, order.leaves_qty);
                            self.fill::<true>(
                                order,
                                timestamp,
                                true,
                                order.price_tick,
                                order.leaves_qty,
                            )?;
                        }
                    }
                }
            }
        }
        self.remove_filled_orders();
        Ok(())
    }

    fn on_best_ask_update(
        &mut self,
        prev_best_tick: i64,
        new_best_tick: i64,
        timestamp: i64,
    ) -> Result<(), BacktestError> {
        // If the best has been significantly updated compared to the previous best, it would be
        // better to iterate orders dict instead of order price ladder.
        {
            let orders = self.orders.clone();
            let mut orders_borrowed = orders.borrow_mut();
            if prev_best_tick == INVALID_MAX
                || (orders_borrowed.len() as i64) < prev_best_tick - new_best_tick
            {
                for (_, order) in orders_borrowed.iter_mut() {
                    if order.side == Side::Buy && order.price_tick >= new_best_tick {
                        self.filled_orders.push(order.order_id);
                        pf_record(&PF_BEST_N, &PF_BEST_Q, order.leaves_qty);
                        self.fill::<true>(
                            order,
                            timestamp,
                            true,
                            order.price_tick,
                            order.leaves_qty,
                        )?;
                    }
                }
            } else {
                for t in new_best_tick..prev_best_tick {
                    if let Some(order_ids) = self.buy_orders.get(&t) {
                        for order_id in order_ids.clone().iter() {
                            self.filled_orders.push(*order_id);
                            let order = orders_borrowed.get_mut(order_id).unwrap();
                            pf_record(&PF_BEST_N, &PF_BEST_Q, order.leaves_qty);
                            self.fill::<true>(
                                order,
                                timestamp,
                                true,
                                order.price_tick,
                                order.leaves_qty,
                            )?;
                        }
                    }
                }
            }
        }
        self.remove_filled_orders();
        Ok(())
    }

    /// `CROSS_FILL_DISPLAYED`: the feed has just added `added` on the bid (`bid == true`) or
    /// ask side at `price_tick`. Our resting orders on the other side priced at or through that
    /// level would have been met by it first, so it is handed out to them, best price first
    /// and the older order first at one price, never more than `added` in all.
    fn fill_from_added(
        &mut self,
        bid: bool,
        price_tick: i64,
        added: f64,
        timestamp: i64,
    ) -> Result<(), BacktestError> {
        {
            let orders = self.orders.clone();
            let mut orders_borrowed = orders.borrow_mut();
            if orders_borrowed.is_empty() {
                return Ok(());
            }
            let mut targets: Vec<(i64, OrderId)> = orders_borrowed
                .values()
                .filter(|o| {
                    if bid {
                        o.side == Side::Sell && o.price_tick <= price_tick
                    } else {
                        o.side == Side::Buy && o.price_tick >= price_tick
                    }
                })
                .map(|o| (if bid { o.price_tick } else { -o.price_tick }, o.order_id))
                .collect();
            if targets.is_empty() {
                return Ok(());
            }
            targets.sort_unstable();
            let lot_size = self.depth.lot_size();
            let mut remaining = added;
            for (_, order_id) in targets {
                let order = orders_borrowed.get_mut(&order_id).unwrap();
                // Whole lots: the feed and the orders are in lots, the running difference is not
                // exactly.
                let exec_qty = (order.leaves_qty.min(remaining) / lot_size).round() * lot_size;
                if exec_qty <= 0.0 {
                    break;
                }
                remaining -= exec_qty;
                pf_record(&PF_BEST_N, &PF_BEST_Q, exec_qty);
                self.fill::<true>(order, timestamp, true, order.price_tick, exec_qty)?;
                if order.status == Status::Filled {
                    self.filled_orders.push(order.order_id);
                }
            }
        }
        self.remove_filled_orders();
        Ok(())
    }

    // Taker walks below (FOK/IOC/GTC/Market) use fill::<true> so EVERY piece makes a response
    // carrying its own exec_price/exec_qty. The single post-ack echo only reports the LAST
    // piece in exec_qty, which starved the local fill accounting of all earlier pieces (and an
    // IOC that partially fills then expires reported Status::Expired -> zero was accounted).
    // The local side de-duplicates via cumulative-delta accounting, so the extra terminal echo
    // is harmless.
    fn ack_new(&mut self, order: &mut Order, timestamp: i64) -> Result<(), BacktestError> {
        if self.orders.borrow().contains_key(&order.order_id) {
            return Err(BacktestError::OrderIdExist);
        }

        if order.side == Side::Buy {
            match order.order_type {
                OrdType::Limit => {
                    // Checks if the buy order price is greater than or equal to the current best ask.
                    if order.price_tick >= self.depth.best_ask_tick() {
                        match order.time_in_force {
                            TimeInForce::GTX => {
                                order.status = Status::Expired;
                                order.exch_timestamp = timestamp;
                                Ok(())
                            }
                            TimeInForce::FOK => {
                                // The order must be executed immediately in its entirety; otherwise, the
                                // entire order will be cancelled.
                                let mut execute = false;
                                let mut cum_qty = 0f64;
                                for t in self.depth.best_ask_tick()..=order.price_tick {
                                    cum_qty += self.takeable(true, t, timestamp);
                                    if (cum_qty / self.depth.lot_size()).round()
                                        >= (order.qty / self.depth.lot_size()).round()
                                    {
                                        execute = true;
                                        break;
                                    }
                                }
                                if execute {
                                    for t in self.depth.best_ask_tick()..=order.price_tick {
                                        let qty = self.takeable(true, t, timestamp);
                                        if qty > 0.0 {
                                            let exec_qty = qty.min(order.leaves_qty);
                                            self.fill::<true>(
                                                order, timestamp, false, t, exec_qty,
                                            )?;
                                            self.take(true, t, exec_qty, timestamp);
                                            if order.status == Status::Filled {
                                                return Ok(());
                                            }
                                        }
                                    }
                                    unreachable!();
                                } else {
                                    order.status = Status::Expired;
                                    order.exch_timestamp = timestamp;
                                    Ok(())
                                }
                            }
                            TimeInForce::IOC => {
                                // The order must be executed immediately.
                                for t in self.depth.best_ask_tick()..=order.price_tick {
                                    let qty = self.takeable(true, t, timestamp);
                                    if qty > 0.0 {
                                        let exec_qty = qty.min(order.leaves_qty);
                                        self.fill::<true>(order, timestamp, false, t, exec_qty)?;
                                        self.take(true, t, exec_qty, timestamp);
                                    }
                                    if order.status == Status::Filled {
                                        return Ok(());
                                    }
                                }
                                order.status = Status::Expired;
                                order.exch_timestamp = timestamp;
                                Ok(())
                            }
                            TimeInForce::GTC => {
                                // Takes the market. The stock walk stops one tick short of
                                // the limit because the rest fills at the limit below; with
                                // consumption on nothing fills below, so the limit tick is
                                // walked too.
                                let end_tick = if self.consume_liquidity {
                                    order.price_tick + 1
                                } else {
                                    order.price_tick
                                };
                                for t in self.depth.best_ask_tick()..end_tick {
                                    let qty = self.takeable(true, t, timestamp);
                                    if qty > 0.0 {
                                        let exec_qty = qty.min(order.leaves_qty);
                                        self.fill::<true>(order, timestamp, false, t, exec_qty)?;
                                        self.take(true, t, exec_qty, timestamp);
                                    }
                                    if order.status == Status::Filled {
                                        return Ok(());
                                    }
                                }

                                // The buy order cannot remain in the ask book, as it cannot affect the
                                // market depth during backtesting based on market-data replay. So, even
                                // though it simulates partial fill, if the order size is not small enough,
                                // it introduces unreality.
                                if self.consume_liquidity {
                                    // Filling the rest in full would hand out liquidity that
                                    // is not there; it expires instead.
                                    order.status = Status::Expired;
                                    order.exch_timestamp = timestamp;
                                    return Ok(());
                                }
                                let (price_tick, leaves_qty) = (order.price_tick, order.leaves_qty);
                                self.fill::<true>(order, timestamp, false, price_tick, leaves_qty)
                            }
                            TimeInForce::Unsupported => Err(BacktestError::InvalidOrderRequest),
                        }
                    } else {
                        match order.time_in_force {
                            TimeInForce::GTC | TimeInForce::GTX => {
                                // Initializes the order's queue position.
                                self.queue_model.new_order(order, &self.depth);
                                // instrumentation: USD queued ahead of us at placement
                                self.front_usd.insert(
                                    order.order_id,
                                    self.depth.bid_qty_at_tick(order.price_tick)
                                        * order.price_tick as f64
                                        * self.depth.tick_size(),
                                );
                                order.status = Status::New;
                                // The exchange accepts this order.
                                self.buy_orders
                                    .entry(order.price_tick)
                                    .or_default()
                                    .insert(order.order_id);

                                order.exch_timestamp = timestamp;
                                self.orders
                                    .borrow_mut()
                                    .insert(order.order_id, order.clone());
                                Ok(())
                            }
                            TimeInForce::FOK | TimeInForce::IOC => {
                                order.status = Status::Expired;
                                order.exch_timestamp = timestamp;
                                Ok(())
                            }
                            TimeInForce::Unsupported => Err(BacktestError::InvalidOrderRequest),
                        }
                    }
                }
                OrdType::Market => {
                    // todo: set the proper upper bound.
                    for t in self.depth.best_ask_tick()..(self.depth.best_ask_tick() + 100) {
                        let qty = self.takeable(true, t, timestamp);
                        if qty > 0.0 {
                            let exec_qty = qty.min(order.leaves_qty);
                            self.fill::<true>(order, timestamp, false, t, exec_qty)?;
                            self.take(true, t, exec_qty, timestamp);
                        }
                        if order.status == Status::Filled {
                            return Ok(());
                        }
                    }
                    order.status = Status::Expired;
                    order.exch_timestamp = timestamp;
                    Ok(())
                }
                OrdType::Unsupported => Err(BacktestError::InvalidOrderRequest),
            }
        } else {
            match order.order_type {
                OrdType::Limit => {
                    // Checks if the sell order price is less than or equal to the current best bid.
                    if order.price_tick <= self.depth.best_bid_tick() {
                        match order.time_in_force {
                            TimeInForce::GTX => {
                                order.status = Status::Expired;
                                order.exch_timestamp = timestamp;
                                Ok(())
                            }
                            TimeInForce::FOK => {
                                // The order must be executed immediately in its entirety; otherwise, the
                                // entire order will be cancelled.
                                let mut execute = false;
                                let mut cum_qty = 0f64;
                                for t in (order.price_tick..=self.depth.best_bid_tick()).rev() {
                                    cum_qty += self.takeable(false, t, timestamp);
                                    if (cum_qty / self.depth.lot_size()).round()
                                        >= (order.qty / self.depth.lot_size()).round()
                                    {
                                        execute = true;
                                        break;
                                    }
                                }
                                if execute {
                                    for t in (order.price_tick..=self.depth.best_bid_tick()).rev() {
                                        let qty = self.takeable(false, t, timestamp);
                                        if qty > 0.0 {
                                            let exec_qty = qty.min(order.leaves_qty);
                                            self.fill::<true>(
                                                order, timestamp, false, t, exec_qty,
                                            )?;
                                            self.take(false, t, exec_qty, timestamp);
                                            if order.status == Status::Filled {
                                                return Ok(());
                                            }
                                        }
                                    }
                                    unreachable!();
                                } else {
                                    order.status = Status::Expired;
                                    order.exch_timestamp = timestamp;
                                    Ok(())
                                }
                            }
                            TimeInForce::IOC => {
                                // The order must be executed immediately.
                                for t in (order.price_tick..=self.depth.best_bid_tick()).rev() {
                                    let qty = self.takeable(false, t, timestamp);
                                    if qty > 0.0 {
                                        let exec_qty = qty.min(order.leaves_qty);
                                        self.fill::<true>(order, timestamp, false, t, exec_qty)?;
                                        self.take(false, t, exec_qty, timestamp);
                                    }
                                    if order.status == Status::Filled {
                                        return Ok(());
                                    }
                                }
                                order.status = Status::Expired;
                                order.exch_timestamp = timestamp;
                                Ok(())
                            }
                            TimeInForce::GTC => {
                                // Takes the market.
                                for t in (order.price_tick..=self.depth.best_bid_tick()).rev() {
                                    let qty = self.takeable(false, t, timestamp);
                                    if qty > 0.0 {
                                        let exec_qty = qty.min(order.leaves_qty);
                                        self.fill::<true>(order, timestamp, false, t, exec_qty)?;
                                        self.take(false, t, exec_qty, timestamp);
                                    }
                                    if order.status == Status::Filled {
                                        return Ok(());
                                    }
                                }

                                // The sell order cannot remain in the bid book, as it cannot affect the
                                // market depth during backtesting based on market-data replay. So, even
                                // though it simulates partial fill, if the order size is not small enough,
                                // it introduces unreality.
                                if self.consume_liquidity {
                                    // Filling the rest in full would hand out liquidity that
                                    // is not there; it expires instead.
                                    order.status = Status::Expired;
                                    order.exch_timestamp = timestamp;
                                    return Ok(());
                                }
                                let (price_tick, leaves_qty) = (order.price_tick, order.leaves_qty);
                                self.fill::<true>(order, timestamp, false, price_tick, leaves_qty)
                            }
                            _ => {
                                unreachable!();
                            }
                        }
                    } else {
                        match order.time_in_force {
                            TimeInForce::GTC | TimeInForce::GTX => {
                                // Initializes the order's queue position.
                                self.queue_model.new_order(order, &self.depth);
                                // instrumentation: USD queued ahead of us at placement
                                self.front_usd.insert(
                                    order.order_id,
                                    self.depth.ask_qty_at_tick(order.price_tick)
                                        * order.price_tick as f64
                                        * self.depth.tick_size(),
                                );
                                order.status = Status::New;
                                // The exchange accepts this order.
                                self.sell_orders
                                    .entry(order.price_tick)
                                    .or_default()
                                    .insert(order.order_id);

                                order.exch_timestamp = timestamp;
                                self.orders
                                    .borrow_mut()
                                    .insert(order.order_id, order.clone());
                                Ok(())
                            }
                            TimeInForce::FOK | TimeInForce::IOC => {
                                order.status = Status::Expired;
                                order.exch_timestamp = timestamp;
                                Ok(())
                            }
                            TimeInForce::Unsupported => Err(BacktestError::InvalidOrderRequest),
                        }
                    }
                }
                OrdType::Market => {
                    // todo: set the proper lower bound.
                    for t in ((self.depth.best_bid_tick() - 100)..=self.depth.best_bid_tick()).rev()
                    {
                        let qty = self.takeable(false, t, timestamp);
                        if qty > 0.0 {
                            let exec_qty = qty.min(order.leaves_qty);
                            self.fill::<true>(order, timestamp, false, t, exec_qty)?;
                            self.take(false, t, exec_qty, timestamp);
                        }
                        if order.status == Status::Filled {
                            return Ok(());
                        }
                    }
                    order.status = Status::Expired;
                    order.exch_timestamp = timestamp;
                    Ok(())
                }
                OrdType::Unsupported => Err(BacktestError::InvalidOrderRequest),
            }
        }
    }

    fn ack_cancel(&mut self, order: &mut Order, timestamp: i64) -> Result<(), BacktestError> {
        let exch_order = {
            let mut order_borrowed = self.orders.borrow_mut();
            order_borrowed.remove(&order.order_id)
        };

        if exch_order.is_none() {
            order.req = Status::Rejected;
            order.exch_timestamp = timestamp;
            return Ok(());
        }

        let exch_order = exch_order.unwrap();
        let _ = std::mem::replace(order, exch_order);
        self.front_usd.remove(&order.order_id);

        // Deletes the order.
        if order.side == Side::Buy {
            self.buy_orders
                .get_mut(&order.price_tick)
                .unwrap()
                .remove(&order.order_id);
        } else {
            self.sell_orders
                .get_mut(&order.price_tick)
                .unwrap()
                .remove(&order.order_id);
        }
        order.status = Status::Canceled;
        order.exch_timestamp = timestamp;
        Ok(())
    }

    fn ack_modify<const RESET_QUEUE_POS: bool>(
        &mut self,
        order: &mut Order,
        timestamp: i64,
    ) -> Result<(), BacktestError> {
        let (prev_order_price_tick, prev_leaves_qty, prev_exec_qty) = {
            let order_borrowed = self.orders.borrow();
            let exch_order = order_borrowed.get(&order.order_id);

            // The order can be already deleted due to fill or expiration.
            if exch_order.is_none() {
                order.req = Status::Rejected;
                order.exch_timestamp = timestamp;
                return Ok(());
            }

            let exch_order = exch_order.unwrap();
            (
                exch_order.price_tick,
                exch_order.leaves_qty,
                exch_order.qty - exch_order.leaves_qty,
            )
        };

        // The request's qty is the quantity the order is to have open from now on. The local
        // side books fills from the growth of `qty - leaves_qty`, so that difference must stay
        // the quantity executed over the whole life of the order id: `qty` becomes the new open
        // quantity plus what was executed before the modification. (Before patch v5 the
        // replaced order kept a stale `leaves_qty` and the shrunk one restarted at zero
        // executed: a larger replacement booked a fill that never happened, at price zero,
        // and fills after a modification of a partly filled order were under-counted.)
        let new_leaves_qty = order.qty;

        // The initialization of the order queue position may not occur when the modified quantity
        // is smaller than the previous quantity, depending on the exchanges. It may need to
        // implement exchange-specific specialization.
        if RESET_QUEUE_POS
            || prev_order_price_tick != order.price_tick
            || new_leaves_qty > prev_leaves_qty
        {
            let mut cancel_order = order.clone();
            self.ack_cancel(&mut cancel_order, timestamp)?;
            order.qty = new_leaves_qty + prev_exec_qty;
            order.leaves_qty = new_leaves_qty;
            self.ack_new(order, timestamp)?;
            // todo: Status::Replaced or Status::New?
        } else {
            let mut order_borrowed = self.orders.borrow_mut();
            let exch_order = order_borrowed.get_mut(&order.order_id);
            let exch_order = exch_order.unwrap();

            exch_order.qty = new_leaves_qty + prev_exec_qty;
            exch_order.leaves_qty = new_leaves_qty;
            exch_order.exch_timestamp = timestamp;
            // todo: Status::Replaced or Status::New?
            exch_order.status = Status::New;
            order.qty = new_leaves_qty + prev_exec_qty;
            order.leaves_qty = new_leaves_qty;
            order.exch_timestamp = timestamp;
            order.status = Status::New;
        }
        Ok(())
    }
}

impl<AT, LM, QM, MD, FM> Processor for PartialFillExchange<AT, LM, QM, MD, FM>
where
    AT: AssetType,
    LM: LatencyModel,
    QM: QueueModel<MD>,
    MD: MarketDepth + L2MarketDepth,
    FM: FeeModel,
{
    fn event_seen_timestamp(&self, event: &Event) -> Option<i64> {
        event.is(EXCH_EVENT).then_some(event.exch_ts)
    }

    fn process(&mut self, event: &Event) -> Result<(), BacktestError> {
        if event.is(EXCH_BID_DEPTH_CLEAR_EVENT) {
            self.depth.clear_depth(Side::Buy, event.px);
        } else if event.is(EXCH_ASK_DEPTH_CLEAR_EVENT) {
            self.depth.clear_depth(Side::Sell, event.px);
        } else if event.is(EXCH_DEPTH_CLEAR_EVENT) {
            self.depth.clear_depth(Side::None, 0.0);
        } else if event.is(EXCH_BID_DEPTH_EVENT) || event.is(EXCH_BID_DEPTH_SNAPSHOT_EVENT) {
            let (price_tick, prev_best_bid_tick, best_bid_tick, prev_qty, new_qty, timestamp) =
                self.depth
                    .update_bid_depth(event.px, event.qty, event.exch_ts);
            if self.consume_liquidity {
                let snapshot = event.is(EXCH_BID_DEPTH_SNAPSHOT_EVENT);
                self.on_feed_qty(false, price_tick, prev_qty, new_qty, snapshot);
            }
            self.on_bid_qty_chg(price_tick, prev_qty, new_qty);
            if self.cross_fill == CROSS_FILL_ALL {
                if best_bid_tick > prev_best_bid_tick {
                    self.on_best_bid_update(prev_best_bid_tick, best_bid_tick, timestamp)?;
                }
            } else if self.cross_fill == CROSS_FILL_DISPLAYED
                && !event.is(EXCH_BID_DEPTH_SNAPSHOT_EVENT)
                && price_tick <= best_bid_tick
            {
                // A level above the previous best was not in the book until now, whatever
                // quantity the map still held for it from before the ask came down through it.
                let added = if price_tick > prev_best_bid_tick {
                    new_qty
                } else {
                    new_qty - prev_qty
                };
                if added > 0.0 {
                    self.fill_from_added(true, price_tick, added, timestamp)?;
                }
            }
        } else if event.is(EXCH_ASK_DEPTH_EVENT) || event.is(EXCH_ASK_DEPTH_SNAPSHOT_EVENT) {
            let (price_tick, prev_best_ask_tick, best_ask_tick, prev_qty, new_qty, timestamp) =
                self.depth
                    .update_ask_depth(event.px, event.qty, event.exch_ts);
            if self.consume_liquidity {
                let snapshot = event.is(EXCH_ASK_DEPTH_SNAPSHOT_EVENT);
                self.on_feed_qty(true, price_tick, prev_qty, new_qty, snapshot);
            }
            self.on_ask_qty_chg(price_tick, prev_qty, new_qty);
            if self.cross_fill == CROSS_FILL_ALL {
                if best_ask_tick < prev_best_ask_tick {
                    self.on_best_ask_update(prev_best_ask_tick, best_ask_tick, timestamp)?;
                }
            } else if self.cross_fill == CROSS_FILL_DISPLAYED
                && !event.is(EXCH_ASK_DEPTH_SNAPSHOT_EVENT)
                && price_tick >= best_ask_tick
            {
                let added = if price_tick < prev_best_ask_tick {
                    new_qty
                } else {
                    new_qty - prev_qty
                };
                if added > 0.0 {
                    self.fill_from_added(false, price_tick, added, timestamp)?;
                }
            }
        } else if event.is(EXCH_BUY_TRADE_EVENT) {
            let price_tick = (event.px / self.depth.tick_size()).round() as i64;
            // The print's qty is a SHARED budget consumed across the sell orders it
            // reaches, in price priority (best ask / lowest price first). A small print
            // can therefore only fill up to its actual size -- not every crossed order in
            // full.
            let mut remaining = event.qty;
            {
                let orders = self.orders.clone();
                let mut orders_borrowed = orders.borrow_mut();
                let mut targets: Vec<(i64, OrderId)> = orders_borrowed
                    .values()
                    .filter(|o| o.side == Side::Sell && o.price_tick <= price_tick)
                    .map(|o| (o.price_tick, o.order_id))
                    .collect();
                targets.sort_unstable();                 // ascending price: lowest ask first
                for (_, order_id) in targets {
                    if remaining <= 0.0 {
                        break;
                    }
                    let order = orders_borrowed.get_mut(&order_id).unwrap();
                    self.check_if_sell_filled(order, price_tick, &mut remaining, event.exch_ts)?;
                }
            }
            self.remove_filled_orders();
        } else if event.is(EXCH_SELL_TRADE_EVENT) {
            let price_tick = (event.px / self.depth.tick_size()).round() as i64;
            let mut remaining = event.qty;
            {
                let orders = self.orders.clone();
                let mut orders_borrowed = orders.borrow_mut();
                let mut targets: Vec<(i64, OrderId)> = orders_borrowed
                    .values()
                    .filter(|o| o.side == Side::Buy && o.price_tick >= price_tick)
                    .map(|o| (o.price_tick, o.order_id))
                    .collect();
                targets.sort_unstable_by(|a, b| b.0.cmp(&a.0)); // descending price: highest bid first
                for (_, order_id) in targets {
                    if remaining <= 0.0 {
                        break;
                    }
                    let order = orders_borrowed.get_mut(&order_id).unwrap();
                    self.check_if_buy_filled(order, price_tick, &mut remaining, event.exch_ts)?;
                }
            }
            self.remove_filled_orders();
        }

        Ok(())
    }

    fn process_recv_order(
        &mut self,
        timestamp: i64,
        _wait_resp_order_id: Option<OrderId>,
    ) -> Result<bool, BacktestError> {
        while let Some(mut order) = self.order_e2l.receive(timestamp) {
            // Processes a new order.
            if order.req == Status::New {
                order.req = Status::None;
                self.ack_new(&mut order, timestamp)?;
            }
            // Processes a cancel order.
            else if order.req == Status::Canceled {
                order.req = Status::None;
                self.ack_cancel(&mut order, timestamp)?;
            }
            // Processes a modify order.
            else if order.req == Status::Replaced {
                order.req = Status::None;
                self.ack_modify::<false>(&mut order, timestamp)?;
            } else {
                return Err(BacktestError::InvalidOrderRequest);
            }
            // Makes the response.
            self.order_e2l.respond(order);
        }
        Ok(false)
    }

    fn earliest_recv_order_timestamp(&self) -> i64 {
        self.order_e2l
            .earliest_recv_order_timestamp()
            .unwrap_or(i64::MAX)
    }

    fn earliest_send_order_timestamp(&self) -> i64 {
        self.order_e2l
            .earliest_send_order_timestamp()
            .unwrap_or(i64::MAX)
    }
}

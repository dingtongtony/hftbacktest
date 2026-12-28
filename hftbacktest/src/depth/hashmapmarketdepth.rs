use std::collections::{HashMap, hash_map::Entry};

use super::{ApplySnapshot, INVALID_MAX, INVALID_MIN, L3MarketDepth, L3Order, MarketDepth};
use crate::{
    backtest::{BacktestError, data::Data},
    prelude::{L2MarketDepth, OrderId, Side},
    types::{BUY_EVENT, DEPTH_SNAPSHOT_EVENT, EXCH_EVENT, Event, LOCAL_EVENT, SELL_EVENT},
};

/// L2/L3 Market depth implementation based on a hash map.
///
/// This is considered more robust than a BTreeMap-based Market Depth when it comes to L2 feed.
/// This is because in the BTreeMap-based approach, missing depth feeds can lead to incorrect best
/// bid or ask prices.
/// Specifically, when the best bid or ask is deleted, it may remain in the BTreeMap due to the
/// absence of corresponding depth feeds.
///
/// In contrast, a HashMap-based Market Depth tracks the latest best bid and ask prices, updating
/// them accordingly. This allows for natural refresh of market depth, even in cases where there are
/// missing feeds.
pub struct HashMapMarketDepth {
    pub tick_size: f64,
    pub lot_size: f64,
    pub timestamp: i64,
    pub ask_depth: HashMap<i64, f64>,
    pub bid_depth: HashMap<i64, f64>,
    pub best_bid_tick: i64,
    pub best_ask_tick: i64,
    pub low_bid_tick: i64,
    pub high_ask_tick: i64,
    pub orders: HashMap<OrderId, L3Order>,
}

#[inline(always)]
fn depth_below(depth: &HashMap<i64, f64>, start: i64, end: i64) -> i64 {
    for t in (end..start).rev() {
        if *depth.get(&t).unwrap_or(&0f64) > 0f64 {
            return t;
        }
    }
    INVALID_MIN
}

#[inline(always)]
fn depth_above(depth: &HashMap<i64, f64>, start: i64, end: i64) -> i64 {
    for t in (start + 1)..(end + 1) {
        if *depth.get(&t).unwrap_or(&0f64) > 0f64 {
            return t;
        }
    }
    INVALID_MAX
}

impl HashMapMarketDepth {
    /// Constructs an instance of `HashMapMarketDepth`.
    pub fn new(tick_size: f64, lot_size: f64) -> Self {
        Self {
            tick_size,
            lot_size,
            timestamp: 0,
            ask_depth: HashMap::new(),
            bid_depth: HashMap::new(),
            best_bid_tick: INVALID_MIN,
            best_ask_tick: INVALID_MAX,
            low_bid_tick: INVALID_MAX,
            high_ask_tick: INVALID_MIN,
            orders: HashMap::new(),
        }
    }

    fn add(&mut self, order: L3Order) -> Result<(), BacktestError> {
        let order = match self.orders.entry(order.order_id) {
            Entry::Occupied(_) => return Err(BacktestError::OrderIdExist),
            Entry::Vacant(entry) => entry.insert(order),
        };
        if order.side == Side::Buy {
            *self.bid_depth.entry(order.price_tick).or_insert(0.0) += order.qty;
        } else {
            *self.ask_depth.entry(order.price_tick).or_insert(0.0) += order.qty;
        }
        Ok(())
    }
}

impl L2MarketDepth for HashMapMarketDepth {
    fn update_bid_depth(
        &mut self,
        price: f64,
        qty: f64,
        timestamp: i64,
    ) -> (i64, i64, i64, f64, f64, i64) {
        let price_tick = (price / self.tick_size).round() as i64;
        let qty_lot = (qty / self.lot_size).round() as i64;
        let prev_best_bid_tick = self.best_bid_tick;
        let prev_qty;
        match self.bid_depth.entry(price_tick) {
            Entry::Occupied(mut entry) => {
                prev_qty = *entry.get();
                if qty_lot > 0 {
                    *entry.get_mut() = qty;
                } else {
                    entry.remove();
                }
            }
            Entry::Vacant(entry) => {
                prev_qty = 0f64;
                if qty_lot > 0 {
                    entry.insert(qty);
                }
            }
        }

        if qty_lot == 0 {
            if price_tick == self.best_bid_tick {
                self.best_bid_tick =
                    depth_below(&self.bid_depth, self.best_bid_tick, self.low_bid_tick);
                if self.best_bid_tick == INVALID_MIN {
                    self.low_bid_tick = INVALID_MAX
                }
            }
        } else {
            if price_tick > self.best_bid_tick {
                self.best_bid_tick = price_tick;
                if self.best_bid_tick >= self.best_ask_tick {
                    self.best_ask_tick =
                        depth_above(&self.ask_depth, self.best_bid_tick, self.high_ask_tick);
                }
            }
            self.low_bid_tick = self.low_bid_tick.min(price_tick);
        }
        (
            price_tick,
            prev_best_bid_tick,
            self.best_bid_tick,
            prev_qty,
            qty,
            timestamp,
        )
    }

    fn update_ask_depth(
        &mut self,
        price: f64,
        qty: f64,
        timestamp: i64,
    ) -> (i64, i64, i64, f64, f64, i64) {
        let price_tick = (price / self.tick_size).round() as i64;
        let qty_lot = (qty / self.lot_size).round() as i64;
        let prev_best_ask_tick = self.best_ask_tick;
        let prev_qty;
        match self.ask_depth.entry(price_tick) {
            Entry::Occupied(mut entry) => {
                prev_qty = *entry.get();
                if qty_lot > 0 {
                    *entry.get_mut() = qty;
                } else {
                    entry.remove();
                }
            }
            Entry::Vacant(entry) => {
                prev_qty = 0f64;
                if qty_lot > 0 {
                    entry.insert(qty);
                }
            }
        }

        if qty_lot == 0 {
            if price_tick == self.best_ask_tick {
                self.best_ask_tick =
                    depth_above(&self.ask_depth, self.best_ask_tick, self.high_ask_tick);
                if self.best_ask_tick == INVALID_MAX {
                    self.high_ask_tick = INVALID_MIN
                }
            }
        } else {
            if price_tick < self.best_ask_tick {
                self.best_ask_tick = price_tick;
                if self.best_bid_tick >= self.best_ask_tick {
                    self.best_bid_tick =
                        depth_below(&self.bid_depth, self.best_ask_tick, self.low_bid_tick);
                }
            }
            self.high_ask_tick = self.high_ask_tick.max(price_tick);
        }
        (
            price_tick,
            prev_best_ask_tick,
            self.best_ask_tick,
            prev_qty,
            qty,
            timestamp,
        )
    }

    fn clear_depth(&mut self, side: Side, clear_upto_price: f64) {
        match side {
            Side::Buy => {
                if clear_upto_price.is_finite() {
                    let clear_upto = (clear_upto_price / self.tick_size).round() as i64;
                    // Removes the levels from `clear_upto` to the best bid. This goes over the
                    // levels that exist, not over every tick in between: a clear price far from
                    // the book (snapshots carry them) would otherwise take millions of steps.
                    let best_bid_tick = self.best_bid_tick;
                    if best_bid_tick != INVALID_MIN && clear_upto <= best_bid_tick {
                        self.bid_depth
                            .retain(|&t, _| t < clear_upto || t > best_bid_tick);
                    }
                    self.best_bid_tick =
                        depth_below(&self.bid_depth, clear_upto - 1, self.low_bid_tick);
                } else {
                    self.bid_depth.clear();
                    self.best_bid_tick = INVALID_MIN;
                }
                if self.best_bid_tick == INVALID_MIN {
                    self.low_bid_tick = INVALID_MAX;
                }
            }
            Side::Sell => {
                if clear_upto_price.is_finite() {
                    let clear_upto = (clear_upto_price / self.tick_size).round() as i64;
                    // Removes the levels from the best ask to `clear_upto`; see the bid side.
                    let best_ask_tick = self.best_ask_tick;
                    if best_ask_tick != INVALID_MAX && best_ask_tick <= clear_upto {
                        self.ask_depth
                            .retain(|&t, _| t < best_ask_tick || t > clear_upto);
                    }
                    self.best_ask_tick =
                        depth_above(&self.ask_depth, clear_upto + 1, self.high_ask_tick);
                } else {
                    self.ask_depth.clear();
                    self.best_ask_tick = INVALID_MAX;
                }
                if self.best_ask_tick == INVALID_MAX {
                    self.high_ask_tick = INVALID_MIN;
                }
            }
            Side::None => {
                self.bid_depth.clear();
                self.ask_depth.clear();
                self.best_bid_tick = INVALID_MIN;
                self.best_ask_tick = INVALID_MAX;
                self.low_bid_tick = INVALID_MAX;
                self.high_ask_tick = INVALID_MIN;
            }
            Side::Unsupported => {
                unreachable!();
            }
        }
    }
}

impl MarketDepth for HashMapMarketDepth {
    #[inline(always)]
    fn best_bid(&self) -> f64 {
        if self.best_bid_tick == INVALID_MIN {
            f64::NAN
        } else {
            self.best_bid_tick as f64 * self.tick_size
        }
    }

    #[inline(always)]
    fn best_ask(&self) -> f64 {
        if self.best_ask_tick == INVALID_MAX {
            f64::NAN
        } else {
            self.best_ask_tick as f64 * self.tick_size
        }
    }

    #[inline(always)]
    fn best_bid_tick(&self) -> i64 {
        self.best_bid_tick
    }

    #[inline(always)]
    fn best_ask_tick(&self) -> i64 {
        self.best_ask_tick
    }

    #[inline(always)]
    fn best_bid_qty(&self) -> f64 {
        *self.bid_depth.get(&self.best_bid_tick).unwrap_or(&0.0)
    }

    #[inline(always)]
    fn best_ask_qty(&self) -> f64 {
        *self.ask_depth.get(&self.best_ask_tick).unwrap_or(&0.0)
    }

    #[inline(always)]
    fn tick_size(&self) -> f64 {
        self.tick_size
    }

    #[inline(always)]
    fn lot_size(&self) -> f64 {
        self.lot_size
    }

    #[inline(always)]
    fn bid_qty_at_tick(&self, price_tick: i64) -> f64 {
        *self.bid_depth.get(&price_tick).unwrap_or(&0.0)
    }

    #[inline(always)]
    fn ask_qty_at_tick(&self, price_tick: i64) -> f64 {
        *self.ask_depth.get(&price_tick).unwrap_or(&0.0)
    }
}

impl ApplySnapshot for HashMapMarketDepth {
    fn apply_snapshot(&mut self, data: &Data<Event>) {
        self.best_bid_tick = INVALID_MIN;
        self.best_ask_tick = INVALID_MAX;
        self.low_bid_tick = INVALID_MAX;
        self.high_ask_tick = INVALID_MIN;
        self.bid_depth.clear();
        self.ask_depth.clear();
        for row_num in 0..data.len() {
            let price = data[row_num].px;
            let qty = data[row_num].qty;

            let price_tick = (price / self.tick_size).round() as i64;
            if data[row_num].ev & BUY_EVENT == BUY_EVENT {
                self.best_bid_tick = self.best_bid_tick.max(price_tick);
                self.low_bid_tick = self.low_bid_tick.min(price_tick);
                *self.bid_depth.entry(price_tick).or_insert(0f64) = qty;
            } else if data[row_num].ev & SELL_EVENT == SELL_EVENT {
                self.best_ask_tick = self.best_ask_tick.min(price_tick);
                self.high_ask_tick = self.high_ask_tick.max(price_tick);
                *self.ask_depth.entry(price_tick).or_insert(0f64) = qty;
            }
        }
    }

    fn snapshot(&self) -> Vec<Event> {
        let mut events = Vec::new();

        let mut bid_depth = self
            .bid_depth
            .iter()
            .filter(|&(&px_tick, _)| px_tick <= self.best_bid_tick)
            .map(|(&px_tick, &qty)| (px_tick, qty))
            .collect::<Vec<_>>();
        bid_depth.sort_by(|a, b| b.0.cmp(&a.0));
        for (px_tick, qty) in bid_depth {
            events.push(Event {
                ev: EXCH_EVENT | LOCAL_EVENT | BUY_EVENT | DEPTH_SNAPSHOT_EVENT,
                // todo: it's not a problem now, but it would be better to have valid timestamps.
                exch_ts: 0,
                local_ts: 0,
                px: px_tick as f64 * self.tick_size,
                qty,
                order_id: 0,
                ival: 0,
                fval: 0.0,
            });
        }

        let mut ask_depth = self
            .ask_depth
            .iter()
            .filter(|&(&px_tick, _)| px_tick >= self.best_ask_tick)
            .map(|(&px_tick, &qty)| (px_tick, qty))
            .collect::<Vec<_>>();
        ask_depth.sort_by(|a, b| a.0.cmp(&b.0));
        for (px_tick, qty) in ask_depth {
            events.push(Event {
                ev: EXCH_EVENT | LOCAL_EVENT | SELL_EVENT | DEPTH_SNAPSHOT_EVENT,
                // todo: it's not a problem now, but it would be better to have valid timestamps.
                exch_ts: 0,
                local_ts: 0,
                px: px_tick as f64 * self.tick_size,
                qty,
                order_id: 0,
                ival: 0,
                fval: 0.0,
            });
        }

        events
    }
}

impl L3MarketDepth for HashMapMarketDepth {
    type Error = BacktestError;

    fn add_buy_order(
        &mut self,
        order_id: OrderId,
        px: f64,
        qty: f64,
        timestamp: i64,
    ) -> Result<(i64, i64), Self::Error> {
        let price_tick = (px / self.tick_size).round() as i64;
        self.add(L3Order {
            order_id,
            side: Side::Buy,
            price_tick,
            qty,
            timestamp,
        })?;
        let prev_best_tick = self.best_bid_tick;
        if price_tick > self.best_bid_tick {
            self.best_bid_tick = price_tick;
            if self.best_bid_tick >= self.best_ask_tick {
                self.best_ask_tick =
                    depth_above(&self.ask_depth, self.best_bid_tick, self.high_ask_tick);
            }
        }
        self.low_bid_tick = self.low_bid_tick.min(price_tick);
        Ok((prev_best_tick, self.best_bid_tick))
    }

    fn add_sell_order(
        &mut self,
        order_id: OrderId,
        px: f64,
        qty: f64,
        timestamp: i64,
    ) -> Result<(i64, i64), Self::Error> {
        let price_tick = (px / self.tick_size).round() as i64;
        self.add(L3Order {
            order_id,
            side: Side::Sell,
            price_tick,
            qty,
            timestamp,
        })?;
        let prev_best_tick = self.best_ask_tick;
        if price_tick < self.best_ask_tick {
            self.best_ask_tick = price_tick;
            if self.best_bid_tick >= self.best_ask_tick {
                self.best_bid_tick =
                    depth_below(&self.bid_depth, self.best_ask_tick, self.low_bid_tick);
            }
        }
        self.high_ask_tick = self.high_ask_tick.max(price_tick);
        Ok((prev_best_tick, self.best_ask_tick))
    }

    fn delete_order(
        &mut self,
        order_id: OrderId,
        _timestamp: i64,
    ) -> Result<(Side, i64, i64), Self::Error> {
        let order = self
            .orders
            .remove(&order_id)
            .ok_or(BacktestError::OrderNotFound)?;
        if order.side == Side::Buy {
            let prev_best_tick = self.best_bid_tick;

            let depth_qty = self.bid_depth.get_mut(&order.price_tick).unwrap();
            *depth_qty -= order.qty;
            if (*depth_qty / self.lot_size).round() as i64 == 0 {
                self.bid_depth.remove(&order.price_tick).unwrap();
                if order.price_tick == self.best_bid_tick {
                    self.best_bid_tick =
                        depth_below(&self.bid_depth, self.best_bid_tick, self.low_bid_tick);
                    if self.best_bid_tick == INVALID_MIN {
                        self.low_bid_tick = INVALID_MAX
                    }
                }
            }
            Ok((Side::Buy, prev_best_tick, self.best_bid_tick))
        } else {
            let prev_best_tick = self.best_ask_tick;

            let depth_qty = self.ask_depth.get_mut(&order.price_tick).unwrap();
            *depth_qty -= order.qty;
            if (*depth_qty / self.lot_size).round() as i64 == 0 {
                self.ask_depth.remove(&order.price_tick).unwrap();
                if order.price_tick == self.best_ask_tick {
                    self.best_ask_tick =
                        depth_above(&self.ask_depth, self.best_ask_tick, self.high_ask_tick);
                    if self.best_ask_tick == INVALID_MAX {
                        self.high_ask_tick = INVALID_MIN
                    }
                }
            }
            Ok((Side::Sell, prev_best_tick, self.best_ask_tick))
        }
    }

    fn modify_order(
        &mut self,
        order_id: OrderId,
        px: f64,
        qty: f64,
        timestamp: i64,
    ) -> Result<(Side, i64, i64), Self::Error> {
        let order = self
            .orders
            .get_mut(&order_id)
            .ok_or(BacktestError::OrderNotFound)?;
        if order.side == Side::Buy {
            let prev_best_tick = self.best_bid_tick;
            let price_tick = (px / self.tick_size).round() as i64;
            if price_tick != order.price_tick {
                let depth_qty = self.bid_depth.get_mut(&order.price_tick).unwrap();
                *depth_qty -= order.qty;
                if (*depth_qty / self.lot_size).round() as i64 == 0 {
                    self.bid_depth.remove(&order.price_tick).unwrap();
                    if order.price_tick == self.best_bid_tick {
                        self.best_bid_tick =
                            depth_below(&self.bid_depth, self.best_bid_tick, self.low_bid_tick);
                        if self.best_bid_tick == INVALID_MIN {
                            self.low_bid_tick = INVALID_MAX
                        }
                    }
                }

                order.price_tick = price_tick;
                order.qty = qty;
                order.timestamp = timestamp;

                *self.bid_depth.entry(order.price_tick).or_insert(0.0) += order.qty;

                if price_tick > self.best_bid_tick {
                    self.best_bid_tick = price_tick;
                    if self.best_bid_tick >= self.best_ask_tick {
                        self.best_ask_tick =
                            depth_above(&self.ask_depth, self.best_bid_tick, self.high_ask_tick);
                    }
                }
                self.low_bid_tick = self.low_bid_tick.min(price_tick);
                Ok((Side::Buy, prev_best_tick, self.best_bid_tick))
            } else {
                let depth_qty = self.bid_depth.get_mut(&order.price_tick).unwrap();
                *depth_qty += qty - order.qty;
                order.qty = qty;
                Ok((Side::Buy, self.best_bid_tick, self.best_bid_tick))
            }
        } else {
            let prev_best_tick = self.best_ask_tick;
            let price_tick = (px / self.tick_size).round() as i64;
            if price_tick != order.price_tick {
                let depth_qty = self.ask_depth.get_mut(&order.price_tick).unwrap();
                *depth_qty -= order.qty;
                if (*depth_qty / self.lot_size).round() as i64 == 0 {
                    self.ask_depth.remove(&order.price_tick).unwrap();
                    if order.price_tick == self.best_ask_tick {
                        self.best_ask_tick =
                            depth_above(&self.ask_depth, self.best_ask_tick, self.high_ask_tick);
                        if self.best_ask_tick == INVALID_MAX {
                            self.high_ask_tick = INVALID_MIN
                        }
                    }
                }

                order.price_tick = price_tick;
                order.qty = qty;
                order.timestamp = timestamp;

                *self.ask_depth.entry(order.price_tick).or_insert(0.0) += order.qty;

                if price_tick < self.best_ask_tick {
                    self.best_ask_tick = price_tick;
                    if self.best_bid_tick >= self.best_ask_tick {
                        self.best_bid_tick =
                            depth_below(&self.bid_depth, self.best_ask_tick, self.low_bid_tick);
                    }
                }
                self.high_ask_tick = self.high_ask_tick.max(price_tick);
                Ok((Side::Sell, prev_best_tick, self.best_ask_tick))
            } else {
                let depth_qty = self.ask_depth.get_mut(&order.price_tick).unwrap();
                *depth_qty += qty - order.qty;
                order.qty = qty;
                Ok((Side::Sell, self.best_ask_tick, self.best_ask_tick))
            }
        }
    }

    fn clear_orders(&mut self, side: Side) {
        match side {
            Side::Buy => {
                L2MarketDepth::clear_depth(self, side, f64::NEG_INFINITY);
                let order_ids: Vec<_> = self
                    .orders
                    .iter()
                    .filter(|(_, order)| order.side == Side::Buy)
                    .map(|(order_id, _)| *order_id)
                    .collect();
                order_ids
                    .iter()
                    .for_each(|order_id| _ = self.orders.remove(order_id).unwrap());
            }
            Side::Sell => {
                L2MarketDepth::clear_depth(self, side, f64::INFINITY);
                let order_ids: Vec<_> = self
                    .orders
                    .iter()
                    .filter(|(_, order)| order.side == Side::Sell)
                    .map(|(order_id, _)| *order_id)
                    .collect();
                order_ids
                    .iter()
                    .for_each(|order_id| _ = self.orders.remove(order_id).unwrap());
            }
            Side::None => {
                L2MarketDepth::clear_depth(self, side, f64::NAN);
                self.orders.clear();
            }
            Side::Unsupported => {
                unreachable!();
            }
        }
    }

    fn orders(&self) -> &HashMap<OrderId, L3Order> {
        &self.orders
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        depth::{HashMapMarketDepth, INVALID_MAX, INVALID_MIN, L3MarketDepth, MarketDepth},
        types::Side,
    };

    macro_rules! assert_eq_qty {
        ( $a:expr, $b:expr, $lot_size:ident ) => {{
            assert_eq!(
                ($a / $lot_size).round() as i64,
                ($b / $lot_size).round() as i64
            );
        }};
    }

    #[test]
    fn test_l3_add_delete_buy_order() {
        let lot_size = 0.001;
        let mut depth = HashMapMarketDepth::new(0.1, lot_size);

        let (prev_best, best) = depth.add_buy_order(1, 500.1, 0.001, 0).unwrap();
        assert_eq!(prev_best, INVALID_MIN);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_bid_tick(), 5001);
        assert_eq_qty!(depth.bid_qty_at_tick(5001), 0.001, lot_size);

        assert!(depth.add_buy_order(1, 500.2, 0.001, 0).is_err());

        let (prev_best, best) = depth.add_buy_order(2, 500.3, 0.005, 0).unwrap();
        assert_eq!(prev_best, 5001);
        assert_eq!(best, 5003);
        assert_eq!(depth.best_bid_tick(), 5003);
        assert_eq_qty!(depth.bid_qty_at_tick(5003), 0.005, lot_size);

        let (prev_best, best) = depth.add_buy_order(3, 500.1, 0.005, 0).unwrap();
        assert_eq!(prev_best, 5003);
        assert_eq!(best, 5003);
        assert_eq!(depth.best_bid_tick(), 5003);
        assert_eq_qty!(depth.bid_qty_at_tick(5001), 0.006, lot_size);

        let (prev_best, best) = depth.add_buy_order(4, 500.5, 0.005, 0).unwrap();
        assert_eq!(prev_best, 5003);
        assert_eq!(best, 5005);
        assert_eq!(depth.best_bid_tick(), 5005);
        assert_eq_qty!(depth.bid_qty_at_tick(5005), 0.005, lot_size);

        assert!(depth.delete_order(10, 0).is_err());

        let (side, prev_best, best) = depth.delete_order(2, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5005);
        assert_eq!(best, 5005);
        assert_eq!(depth.best_bid_tick(), 5005);
        assert_eq_qty!(depth.bid_qty_at_tick(5003), 0.0, lot_size);

        let (side, prev_best, best) = depth.delete_order(4, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5005);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_bid_tick(), 5001);
        assert_eq_qty!(depth.bid_qty_at_tick(5005), 0.0, lot_size);

        let (side, prev_best, best) = depth.delete_order(3, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5001);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_bid_tick(), 5001);
        assert_eq_qty!(depth.bid_qty_at_tick(5001), 0.001, lot_size);

        let (side, prev_best, best) = depth.delete_order(1, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5001);
        assert_eq!(best, INVALID_MIN);
        assert_eq!(depth.best_bid_tick(), INVALID_MIN);
        assert_eq_qty!(depth.bid_qty_at_tick(5001), 0.0, lot_size);
    }

    #[test]
    fn test_l3_add_delete_sell_order() {
        let lot_size = 0.001;
        let mut depth = HashMapMarketDepth::new(0.1, lot_size);

        let (prev_best, best) = depth.add_sell_order(1, 500.1, 0.001, 0).unwrap();
        assert_eq!(prev_best, INVALID_MAX);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_ask_tick(), 5001);
        assert_eq_qty!(depth.ask_qty_at_tick(5001), 0.001, lot_size);

        assert!(depth.add_sell_order(1, 500.2, 0.001, 0).is_err());

        let (prev_best, best) = depth.add_sell_order(2, 499.3, 0.005, 0).unwrap();
        assert_eq!(prev_best, 5001);
        assert_eq!(best, 4993);
        assert_eq!(depth.best_ask_tick(), 4993);
        assert_eq_qty!(depth.ask_qty_at_tick(4993), 0.005, lot_size);

        let (prev_best, best) = depth.add_sell_order(3, 500.1, 0.005, 0).unwrap();
        assert_eq!(prev_best, 4993);
        assert_eq!(best, 4993);
        assert_eq!(depth.best_ask_tick(), 4993);
        assert_eq_qty!(depth.ask_qty_at_tick(5001), 0.006, lot_size);

        let (prev_best, best) = depth.add_sell_order(4, 498.5, 0.005, 0).unwrap();
        assert_eq!(prev_best, 4993);
        assert_eq!(best, 4985);
        assert_eq!(depth.best_ask_tick(), 4985);
        assert_eq_qty!(depth.ask_qty_at_tick(4985), 0.005, lot_size);

        assert!(depth.delete_order(10, 0).is_err());

        let (side, prev_best, best) = depth.delete_order(2, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 4985);
        assert_eq!(best, 4985);
        assert_eq!(depth.best_ask_tick(), 4985);
        assert_eq_qty!(depth.ask_qty_at_tick(4993), 0.0, lot_size);

        let (side, prev_best, best) = depth.delete_order(4, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 4985);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_ask_tick(), 5001);
        assert_eq_qty!(depth.ask_qty_at_tick(4985), 0.0, lot_size);

        let (side, prev_best, best) = depth.delete_order(3, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 5001);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_ask_tick(), 5001);
        assert_eq_qty!(depth.ask_qty_at_tick(5001), 0.001, lot_size);

        let (side, prev_best, best) = depth.delete_order(1, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 5001);
        assert_eq!(best, INVALID_MAX);
        assert_eq!(depth.best_ask_tick(), INVALID_MAX);
        assert_eq_qty!(depth.ask_qty_at_tick(5001), 0.0, lot_size);
    }

    #[test]
    fn test_l3_modify_buy_order() {
        let lot_size = 0.001;
        let mut depth = HashMapMarketDepth::new(0.1, lot_size);

        depth.add_buy_order(1, 500.1, 0.001, 0).unwrap();
        depth.add_buy_order(2, 500.3, 0.005, 0).unwrap();
        depth.add_buy_order(3, 500.1, 0.005, 0).unwrap();
        depth.add_buy_order(4, 500.5, 0.005, 0).unwrap();

        assert!(depth.modify_order(10, 500.5, 0.001, 0).is_err());

        let (side, prev_best, best) = depth.modify_order(2, 500.5, 0.001, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5005);
        assert_eq!(best, 5005);
        assert_eq!(depth.best_bid_tick(), 5005);
        assert_eq_qty!(depth.bid_qty_at_tick(5005), 0.006, lot_size);

        let (side, prev_best, best) = depth.modify_order(2, 500.7, 0.002, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5005);
        assert_eq!(best, 5007);
        assert_eq!(depth.best_bid_tick(), 5007);
        assert_eq_qty!(depth.bid_qty_at_tick(5005), 0.005, lot_size);
        assert_eq_qty!(depth.bid_qty_at_tick(5007), 0.002, lot_size);

        let (side, prev_best, best) = depth.modify_order(2, 500.6, 0.002, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5007);
        assert_eq!(best, 5006);
        assert_eq!(depth.best_bid_tick(), 5006);
        assert_eq_qty!(depth.bid_qty_at_tick(5007), 0.0, lot_size);

        let _ = depth.delete_order(4, 0).unwrap();
        let (side, prev_best, best) = depth.modify_order(2, 500.0, 0.002, 0).unwrap();
        assert_eq!(side, Side::Buy);
        assert_eq!(prev_best, 5006);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_bid_tick(), 5001);
        assert_eq_qty!(depth.bid_qty_at_tick(5006), 0.0, lot_size);
        assert_eq_qty!(depth.bid_qty_at_tick(5000), 0.002, lot_size);
    }

    #[test]
    fn test_l3_modify_sell_order() {
        let lot_size = 0.001;
        let mut depth = HashMapMarketDepth::new(0.1, lot_size);

        depth.add_sell_order(1, 500.1, 0.001, 0).unwrap();
        depth.add_sell_order(2, 499.3, 0.005, 0).unwrap();
        depth.add_sell_order(3, 500.1, 0.005, 0).unwrap();
        depth.add_sell_order(4, 498.5, 0.005, 0).unwrap();

        assert!(depth.modify_order(10, 500.5, 0.001, 0).is_err());

        let (side, prev_best, best) = depth.modify_order(2, 498.5, 0.001, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 4985);
        assert_eq!(best, 4985);
        assert_eq!(depth.best_ask_tick(), 4985);
        assert_eq_qty!(depth.ask_qty_at_tick(4985), 0.006, lot_size);

        let (side, prev_best, best) = depth.modify_order(2, 497.7, 0.002, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 4985);
        assert_eq!(best, 4977);
        assert_eq!(depth.best_ask_tick(), 4977);
        assert_eq_qty!(depth.ask_qty_at_tick(4985), 0.005, lot_size);
        assert_eq_qty!(depth.ask_qty_at_tick(4977), 0.002, lot_size);

        let (side, prev_best, best) = depth.modify_order(2, 498.1, 0.002, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 4977);
        assert_eq!(best, 4981);
        assert_eq!(depth.best_ask_tick(), 4981);
        assert_eq_qty!(depth.ask_qty_at_tick(4977), 0.0, lot_size);

        let _ = depth.delete_order(4, 0).unwrap();
        let (side, prev_best, best) = depth.modify_order(2, 500.2, 0.002, 0).unwrap();
        assert_eq!(side, Side::Sell);
        assert_eq!(prev_best, 4981);
        assert_eq!(best, 5001);
        assert_eq!(depth.best_ask_tick(), 5001);
        assert_eq_qty!(depth.ask_qty_at_tick(4981), 0.0, lot_size);
        assert_eq_qty!(depth.ask_qty_at_tick(5002), 0.002, lot_size);
    }
}

/// `clear_depth` with a finite price removes the levels that exist instead of walking every tick.
/// These tests hold it to the loop it replaced.
#[cfg(test)]
mod clear_depth_tests {
    use std::time::{Duration, Instant};

    use super::{HashMapMarketDepth, depth_above, depth_below};
    use crate::{
        depth::{INVALID_MAX, INVALID_MIN, L2MarketDepth},
        types::Side,
    };

    const TICK_SIZE: f64 = 0.1;
    const LOT_SIZE: f64 = 0.001;
    const FAR: i64 = 1_000_000_000;

    fn px(tick: i64) -> f64 {
        tick as f64 * TICK_SIZE
    }

    /// The code before the change, the reference. With `every_tick` it walks every tick between
    /// the clear price and the best, as the old code did. Without, it visits the same range but
    /// only the ticks that have a level, which is what makes a far clear price affordable here.
    fn clear_depth_reference(
        depth: &mut HashMapMarketDepth,
        side: Side,
        clear_upto_price: f64,
        every_tick: bool,
    ) {
        match side {
            Side::Buy => {
                if clear_upto_price.is_finite() {
                    let clear_upto = (clear_upto_price / depth.tick_size).round() as i64;
                    if depth.best_bid_tick != INVALID_MIN {
                        if every_tick {
                            for t in clear_upto..(depth.best_bid_tick + 1) {
                                if depth.bid_depth.contains_key(&t) {
                                    depth.bid_depth.remove(&t);
                                }
                            }
                        } else {
                            let range = clear_upto..(depth.best_bid_tick + 1);
                            let ticks: Vec<i64> = depth
                                .bid_depth
                                .keys()
                                .copied()
                                .filter(|t| range.contains(t))
                                .collect();
                            for t in ticks {
                                depth.bid_depth.remove(&t);
                            }
                        }
                    }
                    depth.best_bid_tick =
                        depth_below(&depth.bid_depth, clear_upto - 1, depth.low_bid_tick);
                } else {
                    depth.bid_depth.clear();
                    depth.best_bid_tick = INVALID_MIN;
                }
                if depth.best_bid_tick == INVALID_MIN {
                    depth.low_bid_tick = INVALID_MAX;
                }
            }
            Side::Sell => {
                if clear_upto_price.is_finite() {
                    let clear_upto = (clear_upto_price / depth.tick_size).round() as i64;
                    if depth.best_ask_tick != INVALID_MAX {
                        if every_tick {
                            for t in depth.best_ask_tick..(clear_upto + 1) {
                                if depth.ask_depth.contains_key(&t) {
                                    depth.ask_depth.remove(&t);
                                }
                            }
                        } else {
                            let range = depth.best_ask_tick..(clear_upto + 1);
                            let ticks: Vec<i64> = depth
                                .ask_depth
                                .keys()
                                .copied()
                                .filter(|t| range.contains(t))
                                .collect();
                            for t in ticks {
                                depth.ask_depth.remove(&t);
                            }
                        }
                    }
                    depth.best_ask_tick =
                        depth_above(&depth.ask_depth, clear_upto + 1, depth.high_ask_tick);
                } else {
                    depth.ask_depth.clear();
                    depth.best_ask_tick = INVALID_MAX;
                }
                if depth.best_ask_tick == INVALID_MAX {
                    depth.high_ask_tick = INVALID_MIN;
                }
            }
            _ => unreachable!(),
        }
    }

    fn bids(depth: &mut HashMapMarketDepth, ticks: &[i64]) {
        for (i, &t) in ticks.iter().enumerate() {
            depth.update_bid_depth(px(t), (i + 1) as f64, 0);
        }
    }

    fn asks(depth: &mut HashMapMarketDepth, ticks: &[i64]) {
        for (i, &t) in ticks.iter().enumerate() {
            depth.update_ask_depth(px(t), (i + 1) as f64, 0);
        }
    }

    /// Levels on both sides, nothing crossed.
    fn two_sided(depth: &mut HashMapMarketDepth) {
        bids(depth, &[90, 95, 98, 99]);
        asks(depth, &[101, 102, 105, 110]);
        assert_eq!((depth.best_bid_tick, depth.best_ask_tick), (99, 101));
    }

    /// A bid above the lowest asks: the asks at 100 and 101 stay in the map below the best ask.
    fn asks_below_best_ask(depth: &mut HashMapMarketDepth) {
        bids(depth, &[90, 95, 99]);
        asks(depth, &[100, 101, 105, 110]);
        depth.update_bid_depth(px(102), 7.0, 0);
        assert_eq!((depth.best_bid_tick, depth.best_ask_tick), (102, 105));
        assert!(depth.ask_depth.contains_key(&100) && depth.ask_depth.contains_key(&101));
    }

    /// An ask below the highest bids: the bids at 98 and 99 stay in the map above the best bid.
    fn bids_above_best_bid(depth: &mut HashMapMarketDepth) {
        bids(depth, &[90, 95, 98, 99]);
        asks(depth, &[101, 105, 110]);
        depth.update_ask_depth(px(97), 7.0, 0);
        assert_eq!((depth.best_bid_tick, depth.best_ask_tick), (95, 97));
        assert!(depth.bid_depth.contains_key(&98) && depth.bid_depth.contains_key(&99));
    }

    fn asks_only(depth: &mut HashMapMarketDepth) {
        asks(depth, &[101, 102, 105, 110]);
        assert_eq!(depth.best_bid_tick, INVALID_MIN);
    }

    fn bids_only(depth: &mut HashMapMarketDepth) {
        bids(depth, &[90, 95, 98, 99]);
        assert_eq!(depth.best_ask_tick, INVALID_MAX);
    }

    fn empty(_depth: &mut HashMapMarketDepth) {}

    /// No best ask and no best bid, yet a level is left in each map.
    fn no_best_but_levels_left(depth: &mut HashMapMarketDepth) {
        asks(depth, &[100, 105]);
        depth.update_bid_depth(px(102), 7.0, 0);
        depth.update_ask_depth(px(105), 0.0, 0);
        assert_eq!(depth.best_ask_tick, INVALID_MAX);
        assert!(depth.ask_depth.contains_key(&100));
        depth.update_ask_depth(px(101), 3.0, 0);
        depth.update_ask_depth(px(101), 0.0, 0);
        depth.update_bid_depth(px(102), 0.0, 0);
        assert_eq!(depth.best_bid_tick, INVALID_MIN);
        depth.update_bid_depth(px(99), 2.0, 0);
        depth.update_ask_depth(px(98), 2.0, 0);
        depth.update_ask_depth(px(98), 0.0, 0);
        assert_eq!((depth.best_bid_tick, depth.best_ask_tick), (INVALID_MIN, INVALID_MAX));
        assert!(depth.bid_depth.contains_key(&99));
    }

    const BOOKS: [(&str, fn(&mut HashMapMarketDepth)); 7] = [
        ("two_sided", two_sided),
        ("asks_below_best_ask", asks_below_best_ask),
        ("bids_above_best_bid", bids_above_best_bid),
        ("asks_only", asks_only),
        ("bids_only", bids_only),
        ("empty", empty),
        ("no_best_but_levels_left", no_best_but_levels_left),
    ];

    fn book(build: fn(&mut HashMapMarketDepth)) -> HashMapMarketDepth {
        let mut depth = HashMapMarketDepth::new(TICK_SIZE, LOT_SIZE);
        build(&mut depth);
        depth
    }

    fn assert_same(a: &HashMapMarketDepth, b: &HashMapMarketDepth, what: &str) {
        assert_eq!(a.bid_depth, b.bid_depth, "bids, {what}");
        assert_eq!(a.ask_depth, b.ask_depth, "asks, {what}");
        assert_eq!(a.best_bid_tick, b.best_bid_tick, "best bid, {what}");
        assert_eq!(a.best_ask_tick, b.best_ask_tick, "best ask, {what}");
        assert_eq!(a.low_bid_tick, b.low_bid_tick, "low bid, {what}");
        assert_eq!(a.high_ask_tick, b.high_ask_tick, "high ask, {what}");
    }

    /// Every clear price around each book: inside it, beyond its far end, on the wrong side of
    /// the best. The new code, the old loop and the old loop over the existing levels only all
    /// leave the same book.
    #[test]
    fn clear_depth_matches_the_tick_by_tick_loop() {
        let mut removed_something = 0;
        for (name, build) in BOOKS {
            for side in [Side::Buy, Side::Sell] {
                for clear_upto in 80..=120 {
                    let what = format!("{name}, {side:?}, clear up to tick {clear_upto}");
                    let before = book(build);
                    let mut new = book(build);
                    let mut old = book(build);
                    let mut old_existing_levels = book(build);
                    new.clear_depth(side, px(clear_upto));
                    clear_depth_reference(&mut old, side, px(clear_upto), true);
                    clear_depth_reference(&mut old_existing_levels, side, px(clear_upto), false);
                    assert_same(&new, &old, &what);
                    assert_same(&old_existing_levels, &old, &what);
                    if new.bid_depth != before.bid_depth || new.ask_depth != before.ask_depth {
                        removed_something += 1;
                    }
                }
                for clear_upto_price in [f64::INFINITY, f64::NEG_INFINITY] {
                    let what = format!("{name}, {side:?}, clear up to {clear_upto_price}");
                    let mut new = book(build);
                    let mut old = book(build);
                    new.clear_depth(side, clear_upto_price);
                    clear_depth_reference(&mut old, side, clear_upto_price, true);
                    assert_same(&new, &old, &what);
                }
            }
        }
        // The comparison is not between books that no clear ever touched.
        assert!(removed_something > 100, "{removed_something}");
    }

    /// The clear prices of snapshots: an ask clear a billion ticks above the book, a bid clear a
    /// billion ticks below. The old loop needs many seconds for one of these.
    #[test]
    fn clear_depth_with_a_far_price_is_prompt() {
        for (name, build) in BOOKS {
            for (side, clear_upto) in [
                (Side::Sell, FAR),
                (Side::Sell, 110 + FAR),
                (Side::Buy, -FAR),
                (Side::Buy, 90 - FAR),
            ] {
                let what = format!("{name}, {side:?}, clear up to tick {clear_upto}");
                let mut new = book(build);
                let mut old_existing_levels = book(build);
                let started = Instant::now();
                new.clear_depth(side, px(clear_upto));
                let elapsed = started.elapsed();
                assert!(elapsed < Duration::from_millis(200), "{what}: {elapsed:?}");
                clear_depth_reference(&mut old_existing_levels, side, px(clear_upto), false);
                assert_same(&new, &old_existing_levels, &what);
                match side {
                    Side::Sell => {
                        assert_eq!(new.best_ask_tick, INVALID_MAX, "{what}");
                        assert_eq!(new.high_ask_tick, INVALID_MIN, "{what}");
                        // Only what sat below the best ask is left.
                        assert!(new.ask_depth.len() <= 2, "{what}");
                    }
                    _ => {
                        assert_eq!(new.best_bid_tick, INVALID_MIN, "{what}");
                        assert_eq!(new.low_bid_tick, INVALID_MAX, "{what}");
                        assert!(new.bid_depth.len() <= 2, "{what}");
                    }
                }
            }
        }
    }

    /// As in the data: the far level itself is in the book (an ask at 3,094 on a coin that trades
    /// at 0.0143) and the clear price of the next snapshot is that level.
    #[test]
    fn clear_depth_removes_a_far_level() {
        let build: fn(&mut HashMapMarketDepth) = |depth| {
            bids(depth, &[1, 95, 99]);
            asks(depth, &[101, 105, FAR]);
        };
        let mut new = book(build);
        let mut old_existing_levels = book(build);
        assert_eq!(new.high_ask_tick, FAR);
        let started = Instant::now();
        new.clear_depth(Side::Sell, px(FAR));
        new.clear_depth(Side::Buy, px(1));
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_millis(200), "{elapsed:?}");
        clear_depth_reference(&mut old_existing_levels, Side::Sell, px(FAR), false);
        clear_depth_reference(&mut old_existing_levels, Side::Buy, px(1), true);
        assert_same(&new, &old_existing_levels, "far level");
        assert!(new.ask_depth.is_empty() && new.bid_depth.is_empty());
        assert_eq!((new.best_bid_tick, new.best_ask_tick), (INVALID_MIN, INVALID_MAX));
        assert_eq!((new.low_bid_tick, new.high_ask_tick), (INVALID_MAX, INVALID_MIN));
    }
}

use std::{ffi::c_void, mem::size_of, ptr::slice_from_raw_parts_mut};

pub use backtest::*;
pub use depth::*;
pub use fuse::*;
#[cfg(feature = "live")]
use hftbacktest::live::{Instrument, LiveBotBuilder};
use hftbacktest::{
    backtest::{
        Asset,
        Backtest,
        DataSource,
        assettype::{InverseAsset, LinearAsset},
        data::{Data, DataPtr, FeedLatencyAdjustment, Reader, read_npz_file},
        models::{
            CommonFees,
            ConstantLatency,
            FlatPerTradeFeeModel,
            IntpOrderLatency,
            L3FIFOQueueModel,
            LogProbQueueFunc,
            LogProbQueueFunc2,
            OrderLatencyRow,
            PowerProbQueueFunc,
            PowerProbQueueFunc2,
            PowerProbQueueFunc3,
            ProbQueueModel,
            RiskAdverseQueueModel,
            TradingQtyFeeModel,
            TradingValueFeeModel,
        },
        order::order_bus,
        proc::{
            L3Local,
            L3NoPartialFillExchange,
            Local,
            LocalProcessor,
            NoPartialFillExchange,
            PartialFillExchange,
            Processor,
        },
        state::State,
    },
    prelude::{ApplySnapshot, Event, HashMapMarketDepth, ROIVectorMarketDepth},
};
use hftbacktest_derive::build_asset;
pub use order::*;
use pyo3::{
    PyTypeInfo,
    exceptions::{PyDeprecationWarning, PyValueError},
    ffi::c_str,
    prelude::*,
};

#[cfg(feature = "live")]
use crate::live::{HashMapMarketDepthLiveBot, ROIVectorMarketDepthLiveBot};

mod backtest;
mod depth;
mod fuse;
#[cfg(feature = "live")]
mod live;
mod order;

#[derive(Clone)]
pub enum AssetType {
    LinearAsset { contract_size: f64 },
    InverseAsset { contract_size: f64 },
}

#[derive(Clone)]
pub enum LatencyModel {
    ConstantLatency {
        entry_latency: i64,
        resp_latency: i64,
    },
    IntpOrderLatency {
        data: Vec<DataSource<OrderLatencyRow>>,
        latency_offset: i64,
    },
}

#[derive(Clone)]
pub enum QueueModel {
    RiskAdverseQueueModel {},
    PowerProbQueueModel { n: f64 },
    LogProbQueueModel {},
    LogProbQueueModel2 {},
    PowerProbQueueModel2 { n: f64 },
    PowerProbQueueModel3 { n: f64 },
    L3FIFOQueueModel {},
}

#[derive(Clone)]
pub enum ExchangeKind {
    NoPartialFillExchange {},
    PartialFillExchange {},
}

#[derive(Clone)]
pub enum FeeModel {
    TradingValueFeeModel { fees: CommonFees },
    TradingQtyFeeModel { fees: CommonFees },
    FlatPerTradeFeeModel { fees: CommonFees },
}

/// Builds a backtesting asset.
#[pyclass(subclass)]
pub struct BacktestAsset {
    data: Vec<DataSource<Event>>,
    asset_type: AssetType,
    latency_model: LatencyModel,
    queue_model: QueueModel,
    exch_kind: ExchangeKind,
    tick_size: f64,
    lot_size: f64,
    last_trades_cap: usize,
    roi_lb: f64,
    roi_ub: f64,
    initial_snapshot: Option<DataSource<Event>>,
    fee_model: FeeModel,
    latency_offset: i64,
    parallel_load: bool,
    consume_liquidity: bool,
    recovery_half_life: i64,
    fast_share: f64,
    fast_half_life: i64,
    cross_fill: u8,
}

unsafe impl Send for BacktestAsset {}
unsafe impl Sync for BacktestAsset {}

#[pymethods]
impl BacktestAsset {
    /// Constructs an instance of `BacktestAsset`.
    #[allow(clippy::new_without_default)]
    #[new]
    pub fn new() -> Self {
        Self {
            data: Vec::new(),
            latency_model: LatencyModel::ConstantLatency {
                entry_latency: 0,
                resp_latency: 0,
            },
            asset_type: AssetType::LinearAsset { contract_size: 1.0 },
            queue_model: QueueModel::LogProbQueueModel2 {},
            tick_size: 0.0,
            lot_size: 0.0,
            exch_kind: ExchangeKind::NoPartialFillExchange {},
            last_trades_cap: 0,
            roi_lb: 0.0,
            roi_ub: 0.0,
            initial_snapshot: None,
            fee_model: FeeModel::TradingValueFeeModel {
                fees: CommonFees::new(0.0, 0.0),
            },
            latency_offset: 0,
            parallel_load: true,
            consume_liquidity: false,
            recovery_half_life: 0,
            fast_share: 0.0,
            fast_half_life: 0,
            cross_fill: 0,
        }
    }

    /// Sets whether to load the next data in parallel with backtesting. This can speed up the
    /// backtest by reducing data loading time, but it also increases memory usage.
    ///
    /// Args:
    ///     preload: whether to preload the next data in parallel with backtesting.
    ///              The default value is `True`.
    pub fn parallel_load(mut slf: PyRefMut<Self>, parallel_load: bool) -> PyRefMut<Self> {
        slf.parallel_load = parallel_load;
        slf
    }

    /// Sets the latency offset to adjust the feed latency by the specified amount. This is
    /// particularly useful in cross-exchange backtesting, where the feed data is collected from a
    /// different site than the one where the strategy is intended to run.
    ///
    /// Args:
    ///     latency_offset: offset to adjust the feed latency by the specified amount.
    ///                     The default value is `0`.
    pub fn latency_offset(mut slf: PyRefMut<Self>, latency_offset: i64) -> PyRefMut<Self> {
        slf.latency_offset = latency_offset;
        slf
    }

    /// Sets the lower bound price of the `ROIVectorMarketDepth <https://docs.rs/hftbacktest/latest/hftbacktest/depth/struct.ROIVectorMarketDepth.html>`_.
    /// Only valid if `ROIVectorMarketDepthBacktest` is built.
    ///
    /// Args:
    ///     roi_lb: the lower bound price of the range of interest.
    pub fn roi_lb(mut slf: PyRefMut<Self>, roi_lb: f64) -> PyRefMut<Self> {
        slf.roi_lb = roi_lb;
        slf
    }

    /// Sets the upper bound price of the `ROIVectorMarketDepth <https://docs.rs/hftbacktest/latest/hftbacktest/depth/struct.ROIVectorMarketDepth.html>`_.
    /// Only valid if `ROIVectorMarketDepthBacktest` is built.
    ///
    /// Args:
    ///     roi_ub: the upper bound price of the range of interest.
    pub fn roi_ub(mut slf: PyRefMut<Self>, roi_ub: f64) -> PyRefMut<Self> {
        slf.roi_ub = roi_ub;
        slf
    }

    pub fn add_file(mut slf: PyRefMut<Self>, data: String) -> PyRefMut<Self> {
        slf.data.push(DataSource::File(data));
        slf
    }

    pub fn _add_data_ndarray(mut slf: PyRefMut<Self>, data: usize, len: usize) -> PyRefMut<Self> {
        let arr = slice_from_raw_parts_mut(data as *mut u8, len * size_of::<Event>());
        let data = unsafe { Data::<Event>::from_data_ptr(DataPtr::from_ptr(arr), 0) };
        slf.data.push(DataSource::Data(data));
        slf
    }

    /// Sets the asset as a `LinearAsset <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/assettype/struct.LinearAsset.html>`_.
    ///
    /// Args:
    ///     contract_size: contract size of the asset.
    pub fn linear_asset(mut slf: PyRefMut<Self>, contract_size: f64) -> PyRefMut<Self> {
        slf.asset_type = AssetType::LinearAsset { contract_size };
        slf
    }

    /// Sets the asset as a `InverseAsset <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/assettype/struct.InverseAsset.html>`_.
    ///
    /// Args:
    ///     contract_size: contract size of the asset.
    pub fn inverse_asset(mut slf: PyRefMut<Self>, contract_size: f64) -> PyRefMut<Self> {
        slf.asset_type = AssetType::InverseAsset { contract_size };
        slf
    }

    /// DEPRECATED: Use `constant_order_latency` instead.
    ///
    /// Uses `ConstantLatency <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ConstantLatency.html>`_
    /// for the order latency model.
    /// The units of the arguments should match the timestamp units of your data. Nanoseconds are
    /// typically used in HftBacktest.
    ///
    /// Args:
    ///     entry_latency: order entry latency.
    ///     resp_latency: order response latency.
    pub fn constant_latency(
        mut slf: PyRefMut<Self>,
        entry_latency: i64,
        resp_latency: i64,
    ) -> PyRefMut<Self> {
        Python::attach(|py| {
            PyErr::warn(
                py,
                &PyDeprecationWarning::type_object(py),
                c_str!("constant_latency() is deprecated; use constant_order_latency()."),
                1,
            )
        })
        .unwrap();

        slf.latency_model = LatencyModel::ConstantLatency {
            entry_latency,
            resp_latency,
        };
        slf
    }

    /// Uses `ConstantLatency <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ConstantLatency.html>`_
    /// for the order latency model.
    /// The units of the arguments should match the timestamp units of your data. Nanoseconds are
    /// typically used in HftBacktest.
    ///
    /// Args:
    ///     entry_latency: order entry latency.
    ///     resp_latency: order response latency.
    pub fn constant_order_latency(
        mut slf: PyRefMut<Self>,
        entry_latency: i64,
        resp_latency: i64,
    ) -> PyRefMut<Self> {
        slf.latency_model = LatencyModel::ConstantLatency {
            entry_latency,
            resp_latency,
        };
        slf
    }

    /// Uses `IntpOrderLatency <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.IntpOrderLatency.html>`_
    /// for the order latency model.
    /// Please see the data format.
    /// The units of the historical latencies should match the timestamp units of your data.
    /// Nanoseconds are typically used in HftBacktest.
    ///
    /// Args:
    ///     data: a list of file paths for the historical order latency data in `npz`.
    ///     latency_offset: the latency offset to adjust the order entry and response latency by the
    ///                     specified amount. This is particularly useful in cross-exchange
    ///                     backtesting, where the feed data is collected from a different site than
    ///                     the one where the strategy is intended to run.
    pub fn intp_order_latency(
        mut slf: PyRefMut<Self>,
        data: Vec<String>,
        latency_offset: i64,
    ) -> PyRefMut<Self> {
        slf.latency_model = LatencyModel::IntpOrderLatency {
            data: data
                .iter()
                .map(|file| DataSource::File(file.to_string()))
                .collect(),
            latency_offset,
        };
        slf
    }

    pub fn _intp_order_latency_ndarray(
        mut slf: PyRefMut<Self>,
        data: usize,
        len: usize,
        latency_offset: i64,
    ) -> PyRefMut<Self> {
        let arr = slice_from_raw_parts_mut(data as *mut u8, len * size_of::<OrderLatencyRow>());
        let data = unsafe { Data::<OrderLatencyRow>::from_data_ptr(DataPtr::from_ptr(arr), 0) };
        slf.latency_model = LatencyModel::IntpOrderLatency {
            data: vec![DataSource::Data(data)],
            latency_offset,
        };
        slf
    }

    /// Uses the `RiskAdverseQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.RiskAdverseQueueModel.html>`_
    /// for the queue position model.
    ///
    /// * `Order Fill - RiskAdverseQueueModel <https://hftbacktest.readthedocs.io/en/latest/order_fill.html#riskaversequeuemodel>`_
    pub fn risk_adverse_queue_model(mut slf: PyRefMut<Self>) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::RiskAdverseQueueModel {};
        slf
    }

    /// Uses the `LogProbQueueModel` for the queue position model.
    ///
    /// Please find the details below.
    ///
    /// * `Order Fill - ProbQueueModel <https://hftbacktest.readthedocs.io/en/latest/order_fill.html#probqueuemodel>`_
    /// * `ProbQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ProbQueueModel.html>`_
    /// * `LogProbQueueFunc <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.LogProbQueueFunc.html>`_
    pub fn log_prob_queue_model(mut slf: PyRefMut<Self>) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::LogProbQueueModel {};
        slf
    }

    /// Uses the `LogProbQueueModel2` for the queue position model.
    ///
    /// Please find the details below.
    ///
    /// * `Order Fill - ProbQueueModel <https://hftbacktest.readthedocs.io/en/latest/order_fill.html#probqueuemodel>`_
    /// * `ProbQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ProbQueueModel.html>`_
    /// * `LogProbQueueFunc2 <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.LogProbQueueFunc2.html>`_
    pub fn log_prob_queue_model2(mut slf: PyRefMut<Self>) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::LogProbQueueModel2 {};
        slf
    }

    /// Uses the `PowerProbQueueModel` for the queue position model.
    ///
    /// Please find the details below.
    ///
    /// * `Order Fill - ProbQueueModel <https://hftbacktest.readthedocs.io/en/latest/order_fill.html#probqueuemodel>`_
    /// * `ProbQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ProbQueueModel.html>`_
    /// * `PowerProbQueueFunc <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.PowerProbQueueFunc.html>`_
    pub fn power_prob_queue_model(mut slf: PyRefMut<Self>, n: f64) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::PowerProbQueueModel { n };
        slf
    }

    /// Uses the `PowerProbQueueModel2` for the queue position model.
    ///
    /// Please find the details below.
    ///
    /// * `Order Fill - ProbQueueModel <https://hftbacktest.readthedocs.io/en/latest/order_fill.html#probqueuemodel>`_
    /// * `ProbQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ProbQueueModel.html>`_
    /// * `PowerProbQueueFunc2 <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.PowerProbQueueFunc2.html>`_
    pub fn power_prob_queue_model2(mut slf: PyRefMut<Self>, n: f64) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::PowerProbQueueModel2 { n };
        slf
    }

    /// Uses the `PowerProbQueueModel3` for the queue position model.
    ///
    /// Please find the details below.
    ///
    /// * `Order Fill - ProbQueueModel <https://hftbacktest.readthedocs.io/en/latest/order_fill.html#probqueuemodel>`_
    /// * `ProbQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.ProbQueueModel.html>`_
    /// * `PowerProbQueueFunc3 <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.PowerProbQueueFunc3.html>`_
    pub fn power_prob_queue_model3(mut slf: PyRefMut<Self>, n: f64) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::PowerProbQueueModel3 { n };
        slf
    }

    /// Uses the `L3FIFOQueueModel` for the queue position model.
    ///
    /// Please find the details below.
    ///
    /// * `Order Fill <https://hftbacktest.readthedocs.io/en/latest/order_fill.html>`_
    /// * `L3FIFOQueueModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.L3FIFOQueueModel.html>`_
    pub fn l3_fifo_queue_model(mut slf: PyRefMut<Self>) -> PyRefMut<Self> {
        slf.queue_model = QueueModel::L3FIFOQueueModel {};
        slf
    }

    /// Sets the initial snapshot.
    pub fn initial_snapshot(mut slf: PyRefMut<Self>, file: String) -> PyRefMut<Self> {
        slf.initial_snapshot = Some(DataSource::File(file));
        slf
    }

    pub fn _initial_snapshot_ndarray(
        mut slf: PyRefMut<Self>,
        data: usize,
        len: usize,
    ) -> PyRefMut<Self> {
        let arr = slice_from_raw_parts_mut(data as *mut u8, len * size_of::<Event>());
        let data = unsafe { Data::<Event>::from_data_ptr(DataPtr::from_ptr(arr), 0) };
        slf.initial_snapshot = Some(DataSource::Data(data));
        slf
    }

    /// Sets the tick size of the asset.
    pub fn tick_size(mut slf: PyRefMut<Self>, tick_size: f64) -> PyRefMut<Self> {
        slf.tick_size = tick_size;
        slf
    }

    /// Sets the lot size of the asset.
    pub fn lot_size(mut slf: PyRefMut<Self>, lot_size: f64) -> PyRefMut<Self> {
        slf.lot_size = lot_size;
        slf
    }

    /// Uses the `NoPartiallFillExchange <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/proc/struct.NoPartialFillExchange.html>`_
    /// for the exchange model.
    pub fn no_partial_fill_exchange(mut slf: PyRefMut<Self>) -> PyRefMut<Self> {
        slf.exch_kind = ExchangeKind::NoPartialFillExchange {};
        slf
    }

    /// Uses the `PartiallFillExchange <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/proc/struct.PartialFillExchange.html>`_
    /// for the exchange model.
    pub fn partial_fill_exchange(mut slf: PyRefMut<Self>) -> PyRefMut<Self> {
        slf.exch_kind = ExchangeKind::PartialFillExchange {};
        slf
    }

    /// Makes this asset's own taker orders use up the book liquidity they take, so a later
    /// taker order cannot take the same displayed quantity again. Needs the partial-fill
    /// exchange model; building the backtest fails otherwise.
    ///
    /// Args:
    ///     recovery_half_life: Nanoseconds after which half of the taken quantity is assumed
    ///         to have been refilled at its price level. ``0`` (the default) means it comes
    ///         back only when the replayed feed empties or recreates the level.
    ///     fast_share: Share (0 to 1) of every taken quantity that is refilled quickly, with
    ///         ``fast_half_life`` instead of ``recovery_half_life``. Real books refill at two
    ///         speeds: part of a taken level is re-quoted within a second.
    ///     fast_half_life: Half-life in nanoseconds of the fast share; needed when
    ///         ``fast_share`` is above zero.
    #[pyo3(signature = (recovery_half_life=0, fast_share=0.0, fast_half_life=0))]
    pub fn taker_liquidity_consumption(
        mut slf: PyRefMut<Self>,
        recovery_half_life: i64,
        fast_share: f64,
        fast_half_life: i64,
    ) -> PyResult<PyRefMut<Self>> {
        if recovery_half_life < 0 || fast_half_life < 0 {
            return Err(PyErr::new::<PyValueError, _>("half-lives must not be negative."));
        }
        if !(0.0..=1.0).contains(&fast_share) {
            return Err(PyErr::new::<PyValueError, _>("fast_share must be between 0 and 1."));
        }
        if fast_share > 0.0 && fast_half_life == 0 {
            return Err(PyErr::new::<PyValueError, _>(
                "fast_share needs a fast_half_life above zero.",
            ));
        }
        slf.consume_liquidity = true;
        slf.recovery_half_life = recovery_half_life;
        slf.fast_share = fast_share;
        slf.fast_half_life = fast_half_life;
        Ok(slf)
    }

    /// Stops the replayed book from filling a resting order in full when the opposite best
    /// price reaches or passes the order's price. By default it does, whatever the size of the
    /// order, which hands a hypothetical order volume the market never traded. Needs the
    /// partial-fill exchange model; building the backtest fails otherwise.
    ///
    /// Args:
    ///     displayed: ``True`` (the default): quantity the feed adds on the opposite side at
    ///         or through the order's price fills it, and no more than that quantity.
    ///         ``False``: the book fills nothing, only trades do.
    #[pyo3(signature = (displayed=true))]
    pub fn book_cross_fill_cap(mut slf: PyRefMut<Self>, displayed: bool) -> PyRefMut<Self> {
        slf.cross_fill = if displayed { 1 } else { 2 };
        slf
    }

    /// Sets the initial capacity of the vector storing the last market trades.
    /// The default value is `0`, indicating that no last trades are stored.
    pub fn last_trades_capacity(mut slf: PyRefMut<Self>, capacity: usize) -> PyRefMut<Self> {
        slf.last_trades_cap = capacity;
        slf
    }

    /// Uses `TradingValueFeeModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.TradingValueFeeModel.html>`_.
    /// A negative fee represents rebates.
    pub fn trading_value_fee_model(
        mut slf: PyRefMut<Self>,
        maker_fee: f64,
        taker_fee: f64,
    ) -> PyRefMut<Self> {
        slf.fee_model = FeeModel::TradingValueFeeModel {
            fees: CommonFees::new(maker_fee, taker_fee),
        };
        slf
    }

    /// Uses `TradingQtyFeeModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.TradingQtyFeeModel.html>`_.
    /// A negative fee represents rebates.
    pub fn trading_qty_fee_model(
        mut slf: PyRefMut<Self>,
        maker_fee: f64,
        taker_fee: f64,
    ) -> PyRefMut<Self> {
        slf.fee_model = FeeModel::TradingQtyFeeModel {
            fees: CommonFees::new(maker_fee, taker_fee),
        };
        slf
    }

    /// Uses `FlatPerTradeFeeModel <https://docs.rs/hftbacktest/latest/hftbacktest/backtest/models/struct.FlatPerTradeFeeModel.html>`_.
    /// A negative fee represents rebates.
    pub fn flat_per_trade_fee_model(
        mut slf: PyRefMut<Self>,
        maker_fee: f64,
        taker_fee: f64,
    ) -> PyRefMut<Self> {
        slf.fee_model = FeeModel::FlatPerTradeFeeModel {
            fees: CommonFees::new(maker_fee, taker_fee),
        };
        slf
    }
}

#[pymodule]
fn _hftbacktest(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_hashmap_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(build_roivec_backtest, m)?)?;
    #[cfg(feature = "live")]
    m.add_function(wrap_pyfunction!(build_hashmap_livebot, m)?)?;
    #[cfg(feature = "live")]
    m.add_function(wrap_pyfunction!(build_roivec_livebot, m)?)?;
    m.add_class::<BacktestAsset>()?;
    m.add_class::<LiveInstrument>()?;
    m.add_function(wrap_pyfunction!(partial_fill_path_stats, m)?)?;
    m.add_function(wrap_pyfunction!(pf_patch_version, m)?)?;
    Ok(())
}

/// Version of the custom partial-fill patch.
/// 1 = budget-capped partial fills + halt fixes (2026-06).
/// 2 = v1 + delta-based local fill accounting (kills cancel-reject phantom fills) +
///     per-piece taker-walk responses (multi-level IOC/FOK/GTC/Market fills fully reach
///     the local position/balance instead of only the last piece) (2026-07-02).
/// 3 = v2 + optional taker liquidity consumption, `BacktestAsset.taker_liquidity_consumption`
///     (off by default; results without it are unchanged) (2026-12-24).
/// 4 = v3 + the taken quantity can recover at two speeds (`fast_share`, `fast_half_life`);
///     without them v3 results are unchanged (2026-12-24).
/// 5 = v4 + `modify` keeps the local fill accounting right: `qty - leaves_qty` of a modified
///     order stays the quantity executed over the life of its id, so a replacement with a
///     larger quantity no longer books a fill that never happened and fills after a
///     modification of a partly filled order are counted in full. Runs that never call
///     `modify` are unchanged (2026-12-25).
/// 6 = v5 + optional book-cross fill cap, `BacktestAsset.book_cross_fill_cap`: the book moving
///     to or through the price of a resting order no longer fills it in full (off by default;
///     results without it are unchanged) (2026-12-26).
/// 7 = v6 + clearing one side of the book up to a price no longer walks every tick between the
///     best price and the clear price (a far clear price in a snapshot took seconds; the
///     resulting book is the same), and the array book (`ROIVectorMarketDepth`) clears asks up
///     to a price inside the range of interest instead of leaving them in place (2026-12-28).
#[pyfunction]
pub fn pf_patch_version() -> u32 {
    7
}

/// Read and RESET the PartialFillExchange fill-path counters since the last call:
/// [equal_n, equal_qty, cross_n, cross_qty, best_n, best_qty, eq_front_usd_sum, eq_front_n].
/// equal = same-price (queue-model-gated) fills, cross = trade-through-price, best = book-cross.
/// Qty in lots. eq_front_usd_sum/eq_front_n = avg USD queued ahead of us at placement for
/// orders that EQUAL-filled (counted once per order).
#[pyfunction]
pub fn partial_fill_path_stats() -> [f64; 8] {
    let s = hftbacktest::backtest::proc::pf_take_stats();
    [
        s[0] as f64,
        s[1] as f64 / 1000.0,
        s[2] as f64,
        s[3] as f64 / 1000.0,
        s[4] as f64,
        s[5] as f64 / 1000.0,
        s[6] as f64 / 100.0,
        s[7] as f64,
    ]
}

type LogProbQueueModelFunc = LogProbQueueFunc;
type LogProbQueueModel2Func = LogProbQueueFunc2;
type PowerProbQueueModelFunc = PowerProbQueueFunc;
type PowerProbQueueModel2Func = PowerProbQueueFunc2;
type PowerProbQueueModel3Func = PowerProbQueueFunc3;

#[pyfunction]
pub fn build_hashmap_backtest(assets: Vec<PyRefMut<BacktestAsset>>) -> PyResult<usize> {
    let mut local = Vec::new();
    let mut exch = Vec::new();
    let mut readers = Vec::new();
    for asset in assets {
        if let (QueueModel::L3FIFOQueueModel {}, ExchangeKind::PartialFillExchange {}) =
            (&asset.queue_model, &asset.exch_kind)
        {
            return PyResult::Err(PyErr::new::<PyValueError, _>(
                "L3PartialFillExchange is unsupported.",
            ));
        }
        if asset.consume_liquidity
            && !matches!(asset.exch_kind, ExchangeKind::PartialFillExchange {})
        {
            return PyResult::Err(PyErr::new::<PyValueError, _>(
                "taker_liquidity_consumption needs partial_fill_exchange.",
            ));
        }
        if asset.cross_fill != 0 && !matches!(asset.exch_kind, ExchangeKind::PartialFillExchange {})
        {
            return PyResult::Err(PyErr::new::<PyValueError, _>(
                "book_cross_fill_cap needs partial_fill_exchange.",
            ));
        }

        let asst = build_asset!(
            asset,
            HashMapMarketDepth,
            [
                LinearAsset { contract_size },
                InverseAsset { contract_size }
            ],
            [
                ConstantLatency {
                    entry_latency,
                    resp_latency
                },
                IntpOrderLatency {
                    data,
                    latency_offset
                }
            ],
            [
                RiskAdverseQueueModel {},
                LogProbQueueModel {},
                LogProbQueueModel2 {},
                PowerProbQueueModel { n },
                PowerProbQueueModel2 { n },
                PowerProbQueueModel3 { n },
                L3FIFOQueueModel {}
            ],
            [NoPartialFillExchange {}, PartialFillExchange {}],
            [
                TradingValueFeeModel { fees },
                TradingQtyFeeModel { fees },
                FlatPerTradeFeeModel { fees },
            ]
        );
        local.push(asst.local);
        exch.push(asst.exch);
        readers.push(asst.reader);
    }

    let hbt = Backtest::new(local, exch, readers);
    Ok(Box::into_raw(Box::new(hbt)) as *mut c_void as usize)
}

#[pyfunction]
pub fn build_roivec_backtest(assets: Vec<PyRefMut<BacktestAsset>>) -> PyResult<usize> {
    let mut local = Vec::new();
    let mut exch = Vec::new();
    let mut readers = Vec::new();

    for asset in assets {
        if let (QueueModel::L3FIFOQueueModel {}, ExchangeKind::PartialFillExchange {}) =
            (&asset.queue_model, &asset.exch_kind)
        {
            return PyResult::Err(PyErr::new::<PyValueError, _>(
                "L3PartialFillExchange is unsupported.",
            ));
        }
        if asset.consume_liquidity
            && !matches!(asset.exch_kind, ExchangeKind::PartialFillExchange {})
        {
            return PyResult::Err(PyErr::new::<PyValueError, _>(
                "taker_liquidity_consumption needs partial_fill_exchange.",
            ));
        }
        if asset.cross_fill != 0 && !matches!(asset.exch_kind, ExchangeKind::PartialFillExchange {})
        {
            return PyResult::Err(PyErr::new::<PyValueError, _>(
                "book_cross_fill_cap needs partial_fill_exchange.",
            ));
        }

        let asst = build_asset!(
            asset,
            ROIVectorMarketDepth,
            [
                LinearAsset { contract_size },
                InverseAsset { contract_size }
            ],
            [
                ConstantLatency {
                    entry_latency,
                    resp_latency
                },
                IntpOrderLatency {
                    data,
                    latency_offset
                }
            ],
            [
                RiskAdverseQueueModel {},
                LogProbQueueModel {},
                LogProbQueueModel2 {},
                PowerProbQueueModel { n },
                PowerProbQueueModel2 { n },
                PowerProbQueueModel3 { n },
                L3FIFOQueueModel {}
            ],
            [NoPartialFillExchange {}, PartialFillExchange {}],
            [
                TradingValueFeeModel { fees },
                TradingQtyFeeModel { fees },
                FlatPerTradeFeeModel { fees },
            ]
        );
        local.push(asst.local);
        exch.push(asst.exch);
        readers.push(asst.reader);
    }

    let hbt = Backtest::new(local, exch, readers);
    Ok(Box::into_raw(Box::new(hbt)) as *mut c_void as usize)
}

/// Builds a live trading instrument.
#[pyclass]
pub struct LiveInstrument {
    connector_name: String,
    symbol: String,
    tick_size: f64,
    lot_size: f64,
    last_trades_cap: usize,
    roi_lb: f64,
    roi_ub: f64,
}

unsafe impl Send for LiveInstrument {}

#[pymethods]
impl LiveInstrument {
    /// Constructs an instance of `LiveInstrument`.
    #[allow(clippy::new_without_default)]
    #[new]
    pub fn new() -> Self {
        Self {
            connector_name: String::new(),
            symbol: String::new(),
            tick_size: 0.0,
            lot_size: 0.0,
            last_trades_cap: 0,
            roi_lb: 0.0,
            roi_ub: 0.0,
        }
    }

    /// Sets a connector name.
    pub fn connector(mut slf: PyRefMut<Self>, name: String) -> PyRefMut<Self> {
        slf.connector_name = name;
        slf
    }

    /// Sets a symbol.
    pub fn symbol(mut slf: PyRefMut<Self>, symbol: String) -> PyRefMut<Self> {
        slf.symbol = symbol;
        slf
    }

    /// Sets the tick size of the asset.
    pub fn tick_size(mut slf: PyRefMut<Self>, tick_size: f64) -> PyRefMut<Self> {
        slf.tick_size = tick_size;
        slf
    }

    /// Sets the lot size of the asset.
    pub fn lot_size(mut slf: PyRefMut<Self>, lot_size: f64) -> PyRefMut<Self> {
        slf.lot_size = lot_size;
        slf
    }

    /// Sets the initial capacity of the vector storing the last market trades.
    /// The default value is `0`, indicating that no last trades are stored.
    pub fn last_trades_capacity(mut slf: PyRefMut<Self>, capacity: usize) -> PyRefMut<Self> {
        slf.last_trades_cap = capacity;
        slf
    }

    /// Sets the lower bound price of the `ROIVectorMarketDepth <https://docs.rs/hftbacktest/latest/hftbacktest/depth/struct.ROIVectorMarketDepth.html>`_.
    /// Only valid if `ROIVectorMarketDepthLiveBot` is built.
    ///
    /// Args:
    ///     roi_lb: the lower bound price of the range of interest.
    pub fn roi_lb(mut slf: PyRefMut<Self>, roi_lb: f64) -> PyRefMut<Self> {
        slf.roi_lb = roi_lb;
        slf
    }

    /// Sets the upper bound price of the `ROIVectorMarketDepth <https://docs.rs/hftbacktest/latest/hftbacktest/depth/struct.ROIVectorMarketDepth.html>`_.
    /// Only valid if `ROIVectorMarketDepthLiveBot` is built.
    ///
    /// Args:
    ///     roi_ub: the upper bound price of the range of interest.
    pub fn roi_ub(mut slf: PyRefMut<Self>, roi_ub: f64) -> PyRefMut<Self> {
        slf.roi_ub = roi_ub;
        slf
    }
}

#[cfg(feature = "live")]
#[pyfunction]
pub fn build_hashmap_livebot(instruments: Vec<PyRefMut<LiveInstrument>>) -> PyResult<usize> {
    let mut builder = LiveBotBuilder::new();
    for instrument in instruments {
        builder = builder.register(Instrument::new(
            &instrument.connector_name,
            &instrument.symbol,
            instrument.tick_size,
            instrument.lot_size,
            HashMapMarketDepth::new(instrument.tick_size, instrument.lot_size),
            instrument.last_trades_cap,
        ));
    }
    let hbt: HashMapMarketDepthLiveBot = builder
        .error_handler(|_error| Ok(()))
        .order_recv_hook(|_prev, _new| Ok(()))
        .build()
        .unwrap();

    Ok(Box::into_raw(Box::new(hbt)) as *mut c_void as usize)
}

#[cfg(feature = "live")]
#[pyfunction]
pub fn build_roivec_livebot(instruments: Vec<PyRefMut<LiveInstrument>>) -> PyResult<usize> {
    let mut builder = LiveBotBuilder::new();
    for instrument in instruments {
        builder = builder.register(Instrument::new(
            &instrument.connector_name,
            &instrument.symbol,
            instrument.tick_size,
            instrument.lot_size,
            ROIVectorMarketDepth::new(
                instrument.tick_size,
                instrument.lot_size,
                instrument.roi_lb,
                instrument.roi_ub,
            ),
            instrument.last_trades_cap,
        ));
    }
    let hbt: ROIVectorMarketDepthLiveBot = builder
        .error_handler(|_error| Ok(()))
        .order_recv_hook(|_prev, _new| Ok(()))
        .build()
        .unwrap();

    Ok(Box::into_raw(Box::new(hbt)) as *mut c_void as usize)
}

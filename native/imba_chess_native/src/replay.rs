//! One native pass over a complete trajectory. The Python-facing sample is
//! still a plain dict so offline tools can inspect and edit targets.
//! The packer consumes those same dicts, preserving recorded legal order.

use crate::{
    board_state::{encode, EncodeConfig},
    gumbel::fsum,
    move_projector::{lookup_move, slot},
    terminal::{insufficient_material, repetition_hash, terminal_value},
};
use cozy_chess::{Board, Color, GameStatus, Move};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyByteArray, PyDict},
};
use std::collections::HashMap;
fn check(ok: bool, why: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(why.to_owned()))
    }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Target {
    move_uci: String,
    move_id: i64,
    legal_ids: Vec<i64>,
    policy: Vec<f64>,
    #[pyo3(default)]
    root_log_priors: Option<Vec<f64>>,
    root_value: f64,
    visits: Vec<u32>,
    qvalues: Vec<f64>,
    #[pyo3(default)]
    improved_wdl: Option<[f64; 3]>,
    #[pyo3(default)]
    search_wdl: Option<[f64; 3]>,
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Game {
    termination: String,
    outcome_white: i64,
    takeover_ply: usize,
    prefix_moves: Vec<String>,
    moves: Vec<String>,
    targets: Vec<Target>,
}

#[pyclass(frozen)]
struct ReplayEncoder {
    vocab_size: usize,
    table: Vec<i64>,
    cfg: EncodeConfig,
    start: i64,
    tokens: (i64, i64, i64),
}

const FIELDS: [&str; 9] = [
    "seq_token_id",
    "turn_id",
    "castle_id",
    "ep_file_id",
    "halfmove_bucket_id",
    "fullmove_bucket_id",
    "prev_move_id",
    "target_move_id",
    "played_by_elo",
];

// Renormalize both distributions in double precision. Search logits can
// differ by a constant and stored probabilities carry FP32 roundoff.
#[pyfunction]
fn replay_surprise(policy: Vec<f64>, logs: Vec<f64>) -> PyResult<f64> {
    Ok(distribution(&policy, &logs)?.0)
}

fn distribution(pol: &[f64], logs: &[f64]) -> PyResult<(f64, Vec<f64>)> {
    check(
        !pol.is_empty() && logs.len() == pol.len(),
        "actor log priors must be aligned",
    )?;
    let n = pol.len();
    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<_> = logs.iter().map(|x| (x - max).exp()).collect();
    let sum = fsum(probs.iter().copied());
    let logsum = sum.ln();
    let mass = fsum(pol.iter().copied());
    let kl = fsum((0..n).filter(|&i| pol[i] > 0.).map(|i| {
        let p = pol[i] / mass;
        p * (p.ln() - ((logs[i] - max) - logsum))
    }));
    for p in &mut probs {
        *p = (*p / sum).max(f32::MIN_POSITIVE as f64);
    }

    Ok((if kl > 1e-12 { kl } else { 0. }, probs))
}

fn completed_q(t: &Target, probs: &[f64]) -> PyResult<Vec<f64>> {
    let (v, q) = (&t.visits, &t.qvalues);
    let n = probs.len();
    check(
        v.len() == n && q.len() == n && t.root_value.is_finite() && q.iter().all(|x| x.is_finite()),
        "invalid replay visits or Q values",
    )?;
    let seen = (0..n).filter(|&i| v[i] > 0);
    let z = fsum(seen.clone().map(|i| probs[i]));
    let weighted = fsum(seen.map(|i| probs[i] * q[i] / z));
    let count = v.iter().map(|&n| u64::from(n)).sum::<u64>() as f64;
    let mixed = (t.root_value + count * weighted) / (count + 1.);

    Ok((0..n)
        .map(|i| if v[i] > 0 { q[i] } else { mixed })
        .collect())
}

// Each odd offset switches the mover. Beyond the end of the game the
// absorbing result is already expressed from the original mover's side.
#[pyfunction]
fn replay_future(
    rows: Vec<Option<[f64; 3]>>,
    plies: usize,
    outcome: [f64; 3],
    source: &str,
) -> PyResult<[f64; 3]> {
    future_wdl(&rows, plies, outcome, source)
}

fn future_wdl(
    rows: &[Option<[f64; 3]>],
    plies: usize,
    outcome: [f64; 3],
    source: &str,
) -> PyResult<[f64; 3]> {
    check(plies > 0, "value_future_plies must be positive")?;
    let k = plies.min(rows.len());
    let mut total = outcome.map(|x| x * (plies - k) as f64);
    for (i, row) in rows.iter().copied().take(k).enumerate() {
        let mut wdl = row.ok_or_else(|| {
            PyValueError::new_err(format!("value_future_mix requires recorded {source}"))
        })?;
        if i % 2 == 0 {
            wdl.reverse();
        }
        for j in 0..3 {
            total[j] += wdl[j];
        }
    }
    Ok(total.map(|x| x / plies as f64))
}

#[pymethods]
impl ReplayEncoder {
    #[new]
    fn new(
        vocab: HashMap<String, i64>,
        start: i64,
        ep_mode: u8,
        clocks: (i64, i64, i64, i64),
        tokens: (i64, i64, i64),
    ) -> PyResult<Self> {
        let vocab_size = vocab.len();
        let mut table = vec![-1; 64 * 64 * 7];
        for (s, id) in vocab {
            if let Ok(m) = s.parse::<Move>() {
                check(
                    (0..vocab_size as i64).contains(&id),
                    "invalid vocabulary index",
                )?;
                table[slot(m)] = id;
            }
        }
        Ok(Self {
            vocab_size,
            table,
            start,
            tokens,
            cfg: EncodeConfig::new(ep_mode, clocks.0, clocks.1, clocks.2, clocks.3)?,
        })
    }

    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        g: Game,
        max_positions: usize,
        mix: f64,
        future_mix: f64,
        plies: usize,
        source: &str,
        preference: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let p = g.takeover_ply;
        let n = g.moves.len();
        check(
            p == g.prefix_moves.len() && n > 0 && g.targets.len() == n,
            "trajectory alignment mismatch",
        )?;
        check(
            p + n < max_positions,
            "trajectory exceeds positional context",
        )?;
        let (bos, event, ignore) = self.tokens;
        let mut fields: [Vec<i64>; 9] = std::array::from_fn(|_| Vec::with_capacity(p + n + 1));
        let mut pieces_out = vec![[0i64; 64]];
        let mut values = vec![[0.; 3]; p + 1];
        let mut outcomes = Vec::with_capacity(n);
        let mut quality = Vec::new();
        let mut surprise = Vec::with_capacity(n);
        let searches: Vec<_> = g
            .targets
            .iter()
            .map(|t| {
                if source == "improved_wdl" {
                    t.improved_wdl
                } else {
                    t.search_wdl
                }
            })
            .collect();
        for (col, x) in fields
            .iter_mut()
            .zip([bos, 0, 0, 0, 0, 0, self.start, ignore, 0])
        {
            col.push(x);
        }
        let mut b = Board::default();
        let mut hashes = Vec::with_capacity(n + p);
        let mut prev = self.start;
        // One generation per ply. Clearing a hit also rejects duplicate IDs.
        let mut legal = vec![0usize; self.vocab_size];
        for (ply, u) in g.prefix_moves.iter().chain(&g.moves).enumerate() {
            let (pieces, [turn, castle, ep, h, f]) = encode(&b, &self.cfg);
            pieces_out.push(pieces.map(i64::from));
            for (col, x) in fields
                .iter_mut()
                .zip([event, turn, castle, ep, h, f, prev, ignore, 0])
            {
                col.push(x);
            }
            let want = u
                .parse::<Move>()
                .map_err(|_| PyValueError::new_err("invalid UCI"))?;
            let mut played = None;
            let mut count = 0;
            let mark = ply + 1;
            b.generate_moves(|group| {
                for mv in group {
                    let m = lookup_move(&b, mv);
                    if m == want {
                        played = Some(mv);
                    }
                    if ply >= p {
                        let id = self.table[slot(m)];
                        if id >= 0 {
                            legal[id as usize] = mark;
                        }
                        count += 1;
                    }
                }
                false
            });
            let mv = played.ok_or_else(|| PyValueError::new_err("illegal move"))?;
            prev = self.table[slot(want)];
            check(prev >= 0, "unknown move")?;
            if ply >= p {
                let i = ply - p;
                let t = &g.targets[i];
                check(
                    t.move_uci == *u && t.move_id == prev && count == t.legal_ids.len(),
                    "played move or legal target count mismatch",
                )?;
                for &id in &t.legal_ids {
                    check(
                        legal.get(id as usize) == Some(&mark),
                        "target must cover each legal move exactly once",
                    )?;
                    legal[id as usize] = 0;
                }

                let sign = if turn == 0 {
                    g.outcome_white
                } else {
                    -g.outcome_white
                };
                let outcome = [-1, 0, 1].map(|x| if x == sign { 1. } else { 0. });
                outcomes.push(outcome);
                let mut label = outcome.map(|x| x * (1. - mix - future_mix));
                if mix > 0. {
                    let current = searches[i].ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "value_search_mix requires recorded {source} at every ply"
                        ))
                    })?;
                    for j in 0..3 {
                        label[j] += mix * current[j];
                    }
                }
                if future_mix > 0. {
                    let end = (i + 1).saturating_add(plies).min(n);
                    let future = future_wdl(&searches[i + 1..end], plies, outcome, source)?;
                    for j in 0..3 {
                        label[j] += future_mix * future[j];
                    }
                }
                values.push(label);
                if let Some(logs) = &t.root_log_priors {
                    let (kl, probs) = distribution(&t.policy, logs)?;
                    surprise.push(kl);
                    if preference {
                        quality.push(completed_q(t, &probs)?);
                    }
                } else {
                    check(
                        !preference,
                        "preference transfer requires saved actor priors",
                    )?;
                    surprise.push(0.);
                }
            }
            hashes.push(repetition_hash(&b));
            b.play_unchecked(mv);
        }
        let value = terminal_value(&b, b.side_to_move() == Color::White, &hashes);
        let reason = if b.status() == GameStatus::Won {
            "checkmate"
        } else if insufficient_material(&b) {
            "insufficient_material"
        } else if !b.generate_moves(|_| true) {
            "stalemate"
        } else if b.halfmove_clock() >= 100
            || (b.halfmove_clock() == 99
                && b.generate_moves(|moves| {
                    moves.into_iter().any(|m| {
                        let mut c = b.clone();
                        c.play_unchecked(m);
                        c.halfmove_clock() == 100 && c.generate_moves(|_| true)
                    })
                }))
        {
            "fifty_moves"
        } else {
            "threefold_repetition"
        };
        check(
            value == Some(g.outcome_white as f64) && reason == g.termination,
            "trajectory outcome does not match actual terminal board",
        )?;

        let d = PyDict::new(py);
        for (key, col) in FIELDS.iter().zip(fields) {
            d.set_item(key, col)?;
        }
        d.set_item("piece_ids", pieces_out)?;
        d.set_item("value_target", values)?;
        d.set_item("policy_surprise", surprise)?;
        if preference {
            d.set_item("completed_q", quality)?;
        }
        if mix > 0. || future_mix > 0. {
            d.set_item("outcome_target", outcomes)?;
        }
        Ok(d)
    }
}

// The wide, variable-length columns dominate Python tensor construction.
// Pack them once into writable bytearrays for torch.frombuffer.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Columns {
    piece_ids: Vec<[i64; 64]>,
    legal_ids: Vec<Vec<i64>>,
    policy: Vec<Vec<f32>>,
    actor_log_priors: Vec<Option<Vec<f32>>>,
    #[pyo3(default)]
    completed_q: Option<Vec<Vec<f32>>>,
}

#[pyfunction]
fn pack_replay<'py>(py: Python<'py>, samples: Vec<Columns>) -> PyResult<Bound<'py, PyDict>> {
    let width = samples
        .iter()
        .flat_map(|s| &s.legal_ids)
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    check(width > 0, "empty supervised batch")?;
    let preference = samples[0].completed_q.is_some();
    let mut ids = Vec::new();
    let mut policy = Vec::new();
    let mut priors = Vec::new();
    let mut quality = Vec::new();
    let mut mask = Vec::new();
    let mut pieces = Vec::new();
    for s in samples {
        pieces.extend(s.piece_ids.into_iter().flatten());
        let n = s.legal_ids.len();
        check(
            preference == s.completed_q.is_some(),
            "mixed preference transfer targets",
        )?;
        check(
            s.policy.len() == n
                && s.actor_log_priors.len() == n
                && s.completed_q.as_ref().is_none_or(|q| q.len() == n),
            "misaligned policy rows",
        )?;
        for i in 0..n {
            let k = s.legal_ids[i].len();
            let end = ids.len() + width;
            check(k > 0 && s.policy[i].len() == k, "misaligned policy")?;
            ids.extend_from_slice(&s.legal_ids[i]);
            policy.extend_from_slice(&s.policy[i]);
            mask.extend(std::iter::repeat_n(1u8, k));
            if let Some(row) = &s.actor_log_priors[i] {
                check(row.len() == k, "misaligned actor priors")?;
                priors.extend_from_slice(row);
            }
            if let Some(q) = &s.completed_q {
                check(q[i].len() == k, "misaligned completed Q")?;
                quality.extend_from_slice(&q[i]);
                quality.resize(end, 0.);
            }
            ids.resize(end, 0);
            policy.resize(end, 0.);
            priors.resize(end, 0.);
            mask.resize(end, 0);
        }
    }
    let d = PyDict::new(py);
    macro_rules! put {
        ($key:expr,$values:expr,$typ:ty) => {{
            let bytes: Vec<u8> = $values.into_iter().flat_map(<$typ>::to_ne_bytes).collect();
            d.set_item($key, PyByteArray::new(py, &bytes))?;
        }};
    }
    put!("piece_ids", pieces, i64);
    put!("legal_ids", ids, i64);
    put!("policy", policy, f32);
    put!("actor_log_priors", priors, f32);
    if preference {
        put!("completed_q", quality, f32);
    }
    d.set_item("legal_mask", PyByteArray::new(py, &mask))?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ReplayEncoder>()?;
    m.add_function(wrap_pyfunction!(pack_replay, m)?)?;
    m.add_function(wrap_pyfunction!(replay_future, m)?)?;
    m.add_function(wrap_pyfunction!(replay_surprise, m)?)?;
    Ok(())
}

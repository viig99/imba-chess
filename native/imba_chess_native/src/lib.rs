#![allow(non_snake_case)]

use pyo3::prelude::*;

pub mod bitboard;
pub mod board;
pub mod board_builder;
pub mod board_state;
pub mod castle_rights;
pub mod chess_move;
pub mod enums;
pub mod gumbel;
pub mod gumbel_tree;
pub mod leaf_eval;
pub mod move_projector;
mod replay;
pub mod terminal;

// Wave staging assumes Python callers are serialized by the GIL.
#[pymodule(gil_used = true)]
fn imba_chess_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    enums::register(m)?;
    bitboard::register(m)?;
    chess_move::register(m)?;
    castle_rights::register(m)?;
    board::register(m)?;
    board_builder::register(m)?;
    gumbel::register(m)?;
    gumbel_tree::register(m)?;
    leaf_eval::register(m)?;
    move_projector::register(m)?;
    terminal::register(m)?;
    replay::register(m)?;
    board_state::register(m)?;
    Ok(())
}

#!/usr/bin/env python3
"""
Convert PGN files to lc0 V6 training data format for supervised learning.

This script converts chess games in PGN format to the binary training data
format used by the lc0 training pipeline. Each position from the games
becomes a training record with:
- Board representation (104 bit planes)
- Policy (one-hot for the move played, or softmax with temperature)
- Game result (win/draw/loss from perspective of side to move)
- Move metadata

Usage:
    python pgn_to_training_data.py --input games.pgn --output training_data/

Requirements:
    pip install python-chess
"""

import argparse
try:
    import chess
    import chess.pgn
except ImportError:
    print("Error: python-chess is required. Install it with:")
    print("  pip install python-chess")
    exit(1)
import gzip
import io
import numpy as np
import os
import struct
import sys
from pathlib import Path
from typing import Optional, List, Tuple

# Import policy index for move encoding
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy_index import policy_index


# V6 format constants
V6_VERSION = struct.pack('i', 6)
CLASSICAL_INPUT = struct.pack('i', 1)  # Input format type
V6_STRUCT_STRING = '4si7432s832sBBBBBBBbfffffffffffffffIHH4H'


def board_to_planes(board: chess.Board) -> Tuple[bytes, int, int, int, int, int, int]:
    """
    Convert a chess.Board to 104 bit planes (832 bytes) plus metadata.

    Returns:
        planes: 832 bytes of packed bit planes
        us_ooo: our queenside castling rights
        us_oo: our kingside castling rights
        them_ooo: their queenside castling rights
        them_oo: their kingside castling rights
        stm_or_ep: side to move (classical) or en passant file (input format 3+)
        rule50: fifty move rule counter
    """
    # We need 13 planes per side for 8 history positions = 104 planes total
    # But for supervised learning, we only have current position, so we repeat it

    # Piece planes (6 piece types * 2 colors = 12 planes per position)
    # Plus 1 repetition plane = 13 planes per position
    # 8 history positions = 104 planes

    planes = []

    # Get pieces from perspective of side to move
    if board.turn == chess.WHITE:
        our_color = chess.WHITE
        their_color = chess.BLACK
    else:
        our_color = chess.BLACK
        their_color = chess.WHITE

    # Generate planes for current position (repeated 8 times for history)
    for history_idx in range(8):
        # Our pieces: P, N, B, R, Q, K
        for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                          chess.ROOK, chess.QUEEN, chess.KING]:
            plane = np.zeros(64, dtype=np.uint8)
            for sq in board.pieces(piece_type, our_color):
                # Flip perspective if black to move
                if board.turn == chess.BLACK:
                    sq = chess.square_mirror(sq)
                plane[sq] = 1
            planes.append(np.packbits(plane[::-1]))  # Reverse for correct bit order

        # Their pieces: P, N, B, R, Q, K
        for piece_type in [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                          chess.ROOK, chess.QUEEN, chess.KING]:
            plane = np.zeros(64, dtype=np.uint8)
            for sq in board.pieces(piece_type, their_color):
                if board.turn == chess.BLACK:
                    sq = chess.square_mirror(sq)
                plane[sq] = 1
            planes.append(np.packbits(plane[::-1]))

        # Repetition plane (all zeros for supervised learning - we don't track repetitions)
        planes.append(np.zeros(8, dtype=np.uint8))

    # Pack all planes into bytes
    planes_bytes = b''.join([p.tobytes() for p in planes])
    assert len(planes_bytes) == 832, f"Expected 832 bytes, got {len(planes_bytes)}"

    # Castling rights from our perspective
    if board.turn == chess.WHITE:
        us_ooo = int(board.has_queenside_castling_rights(chess.WHITE))
        us_oo = int(board.has_kingside_castling_rights(chess.WHITE))
        them_ooo = int(board.has_queenside_castling_rights(chess.BLACK))
        them_oo = int(board.has_kingside_castling_rights(chess.BLACK))
    else:
        us_ooo = int(board.has_queenside_castling_rights(chess.BLACK))
        us_oo = int(board.has_kingside_castling_rights(chess.BLACK))
        them_ooo = int(board.has_queenside_castling_rights(chess.WHITE))
        them_oo = int(board.has_kingside_castling_rights(chess.WHITE))

    # Side to move or en passant (input format 1 uses stm, format 3+ uses ep)
    # We'll use format 1 (classical) for simplicity
    stm = 0  # Always 0 from our perspective (we're the one to move)

    rule50 = min(board.halfmove_clock, 255)

    return planes_bytes, us_ooo, us_oo, them_ooo, them_oo, stm, rule50


def move_to_policy(board: chess.Board, move: chess.Move) -> np.ndarray:
    """
    Convert a chess move to a policy vector (1858 floats).
    Uses one-hot encoding for the played move.
    """
    policy = np.zeros(1858, dtype=np.float32)

    # Get UCI string for the move
    uci = move.uci()

    # Handle perspective flip for black
    if board.turn == chess.BLACK:
        # Mirror the move
        from_sq = chess.square_mirror(move.from_square)
        to_sq = chess.square_mirror(move.to_square)
        from_name = chess.square_name(from_sq)
        to_name = chess.square_name(to_sq)
        if move.promotion:
            uci = from_name + to_name + chess.piece_symbol(move.promotion)
        else:
            uci = from_name + to_name

    # Find the move in policy index
    try:
        idx = policy_index.index(uci)
        policy[idx] = 1.0
    except ValueError:
        # Move not found in policy index, try with different promotion notation
        if len(uci) == 5:
            # Try lowercase promotion
            uci_lower = uci[:4] + uci[4].lower()
            try:
                idx = policy_index.index(uci_lower)
                policy[idx] = 1.0
            except ValueError:
                print(f"Warning: Move {uci} not found in policy index")
                # Fall back to uniform over legal moves
                legal_moves = list(board.legal_moves)
                policy[:] = 1.0 / len(legal_moves) if legal_moves else 0.0
        else:
            print(f"Warning: Move {uci} not found in policy index")
            legal_moves = list(board.legal_moves)
            policy[:] = 1.0 / len(legal_moves) if legal_moves else 0.0

    return policy


def result_to_value(result: str, board: chess.Board) -> Tuple[float, float]:
    """
    Convert game result string to (result_q, result_d) from perspective of side to move.
    result_q: expected value (-1 to 1)
    result_d: draw probability (0 to 1)
    """
    if result == "1-0":
        # White wins
        if board.turn == chess.WHITE:
            return 1.0, 0.0  # We win
        else:
            return -1.0, 0.0  # We lose
    elif result == "0-1":
        # Black wins
        if board.turn == chess.WHITE:
            return -1.0, 0.0  # We lose
        else:
            return 1.0, 0.0  # We win
    elif result == "1/2-1/2":
        return 0.0, 1.0  # Draw
    else:
        # Unknown result, treat as draw
        return 0.0, 1.0


def create_v6_record(board: chess.Board, move: chess.Move, result: str,
                     plies_remaining: int) -> bytes:
    """
    Create a V6 training record for a position.
    """
    # Get board planes
    planes, us_ooo, us_oo, them_ooo, them_oo, stm, rule50 = board_to_planes(board)

    # Get policy
    policy = move_to_policy(board, move)
    probs = policy.tobytes()
    assert len(probs) == 7432, f"Expected 7432 bytes for policy, got {len(probs)}"

    # Get result
    result_q, result_d = result_to_value(result, board)

    # V6 fields
    version = V6_VERSION
    input_format = 1  # Classical input format

    # Pack various metadata
    invariance_info = 0
    dep_result = 0  # Deprecated, not used in V6

    # Q and D values (use result as the search result too for supervised)
    root_q = result_q
    best_q = result_q
    root_d = result_d
    best_d = result_d

    # Moves left
    root_m = float(plies_remaining)
    best_m = float(plies_remaining)
    plies_left = float(plies_remaining)

    # Played move values (same as best for supervised)
    played_q = result_q
    played_d = result_d
    played_m = float(plies_remaining)

    # Original eval (NaN for supervised - we don't have pre-search eval)
    orig_q = float('nan')
    orig_d = float('nan')
    orig_m = float('nan')

    # Visits (1 for supervised)
    visits = 1

    # Move indices (we'll set to 0 for supervised)
    played_idx = 0
    best_idx = 0

    # Reserved bytes
    reserved = (0, 0, 0, 0)

    # Pack the record
    v6_struct = struct.Struct(V6_STRUCT_STRING)
    record = v6_struct.pack(
        version,
        input_format,
        probs,
        planes,
        us_ooo, us_oo, them_ooo, them_oo,
        stm, rule50, invariance_info, dep_result,
        root_q, best_q, root_d, best_d,
        root_m, best_m, plies_left,
        result_q, result_d,
        played_q, played_d, played_m,
        orig_q, orig_d, orig_m,
        visits,
        played_idx, best_idx,
        *reserved
    )

    return record


def process_game(game: chess.pgn.Game) -> List[bytes]:
    """
    Process a single PGN game and return list of V6 records.
    """
    records = []

    # Get game result
    result = game.headers.get("Result", "*")
    if result == "*":
        # Game not finished, skip
        return records

    # Count total plies
    moves = list(game.mainline_moves())
    total_plies = len(moves)

    if total_plies == 0:
        return records

    # Process each position
    board = game.board()
    for ply_idx, move in enumerate(moves):
        plies_remaining = total_plies - ply_idx

        try:
            record = create_v6_record(board, move, result, plies_remaining)
            records.append(record)
        except Exception as e:
            print(f"Warning: Error processing position at ply {ply_idx}: {e}")

        board.push(move)

    return records


def convert_pgn_to_chunks(input_path: str, output_dir: str,
                          chunk_size: int = 10000,
                          max_games: Optional[int] = None) -> int:
    """
    Convert a PGN file to training data chunks.

    Args:
        input_path: Path to input PGN file
        output_dir: Directory to write output chunks
        chunk_size: Number of positions per chunk file
        max_games: Maximum number of games to process (None for all)

    Returns:
        Total number of positions written
    """
    os.makedirs(output_dir, exist_ok=True)

    total_positions = 0
    total_games = 0
    current_chunk = []
    chunk_idx = 0

    with open(input_path, 'r') as pgn_file:
        while True:
            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break

            if max_games is not None and total_games >= max_games:
                break

            records = process_game(game)
            current_chunk.extend(records)
            total_positions += len(records)
            total_games += 1

            if total_games % 100 == 0:
                print(f"Processed {total_games} games, {total_positions} positions...")

            # Write chunk if it's full
            while len(current_chunk) >= chunk_size:
                chunk_records = current_chunk[:chunk_size]
                current_chunk = current_chunk[chunk_size:]

                chunk_path = os.path.join(output_dir, f"training.{chunk_idx:06d}.gz")
                with gzip.open(chunk_path, 'wb') as f:
                    for record in chunk_records:
                        f.write(record)

                print(f"Wrote chunk {chunk_idx} with {len(chunk_records)} positions")
                chunk_idx += 1

    # Write remaining records
    if current_chunk:
        chunk_path = os.path.join(output_dir, f"training.{chunk_idx:06d}.gz")
        with gzip.open(chunk_path, 'wb') as f:
            for record in current_chunk:
                f.write(record)
        print(f"Wrote final chunk {chunk_idx} with {len(current_chunk)} positions")

    print(f"\nConversion complete!")
    print(f"Total games: {total_games}")
    print(f"Total positions: {total_positions}")
    print(f"Output directory: {output_dir}")

    return total_positions


def main():
    parser = argparse.ArgumentParser(
        description="Convert PGN files to lc0 training data format"
    )
    parser.add_argument("--input", "-i", required=True,
                       help="Input PGN file path")
    parser.add_argument("--output", "-o", required=True,
                       help="Output directory for training chunks")
    parser.add_argument("--chunk-size", type=int, default=10000,
                       help="Number of positions per chunk (default: 10000)")
    parser.add_argument("--max-games", type=int, default=None,
                       help="Maximum number of games to process")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    convert_pgn_to_chunks(
        args.input,
        args.output,
        chunk_size=args.chunk_size,
        max_games=args.max_games
    )


if __name__ == "__main__":
    main()

"""Local synthetic 80-byte jobs. No mining pools or physical devices."""
from dataclasses import dataclass
import hashlib
import random
import struct
import time


def sha256d(header: bytes) -> bytes:
    if len(header) != 80:
        raise ValueError('Expected 80-byte header')
    return hashlib.sha256(hashlib.sha256(header).digest()).digest()


def job_prefix(seed: int, token: int) -> bytes:
    # Bitcoin-header layout; synthetic payload, not a real block.
    key = struct.pack('<II', seed, token)
    return (struct.pack('<I', 0x20000000) + hashlib.sha256(b'prev'+key).digest()
            + hashlib.sha256(b'route'+key).digest()
            + struct.pack('<II', 0, 0x1d00ffff))


@dataclass(frozen=True)
class Hit:
    nonce: int
    trials: int


def find_hit(prefix: bytes, zero_bits: int = 8, max_trials: int = 1 << 20, start_nonce: int = 0) -> Hit:
    # Reduced-difficulty CPU emulator. The 32-bit baseline of BM13xx is NOT emulated
    # at full cost in the benchmark. Version rolling and transport are not modeled.
    if len(prefix) != 76 or not 0 <= zero_bits <= 256 or not 1 <= max_trials <= 2**32 or not 0 <= start_nonce < 2**32:
        raise ValueError('Invalid job')
    target = 1 << (256-zero_bits)
    for offset in range(max_trials):
        nonce = (start_nonce + offset) & 0xffffffff
        digest = sha256d(prefix + struct.pack('<I', nonce))
        if int.from_bytes(digest, 'little') < target:
            return Hit(nonce, offset+1)
    raise TimeoutError('No matching nonce in search budget')


def decode_route(nonce: int, depth: int, experts: int = 4) -> list[int]:
    # Each two bits choose one of four experts. This uses only returned nonce.
    if experts != 4 or not 1 <= depth <= 16:
        raise ValueError('Four experts and 1..16 layers supported')
    return [(nonce >> (2 * layer)) & 3 for layer in range(depth)]


def make_routes(mode: str, seed: int, depth: int, vocab: int = 256, zero_bits: int = 8):
    start = time.perf_counter()
    if mode == 'sha':
        # Uniform starting offsets from the same PRNG used by the control.
        # This prevents the short toy sweep from concentrating all routes in
        # the low nonce range. Actual chip ordering must be measured separately.
        rng = random.Random(seed)
        table, trials = [], 0
        for token in range(vocab):
            hit = find_hit(job_prefix(seed, token), zero_bits, start_nonce=rng.getrandbits(32))
            table.append(decode_route(hit.nonce, depth))
            trials += hit.trials
    elif mode == 'prng':
        rng = random.Random(seed)
        table, trials = [decode_route(rng.getrandbits(32), depth) for _ in range(vocab)], 0
    elif mode == 'dense':
        table, trials = [[0]*depth for _ in range(vocab)], 0
    else:
        raise ValueError(mode)
    return table, {'sha_trials': trials, 'route_seconds': time.perf_counter()-start}

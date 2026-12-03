"""A single finite update with an analytically known state, no model needed."""
import ctypes as c
import sys

delta = c.CDLL(sys.argv[1]).ssm_delta_f32_forth_neon
delta.argtypes = [c.c_void_p] * 8
delta.restype = None
for width in (1, 3, 4, 5, 7, 8, 128):
    # Zero old state, v=2, beta=1, all k=3 => every corrected entry is 6.
    state = (c.c_float * (width * width))()
    vec = c.c_float * width
    ones = vec(*([1] * width))
    keys = vec(*([3] * width))
    values = vec(*([2] * width))
    out = vec()
    dims = (c.c_size_t * 3)(1, 1, width)
    delta(state, ones, keys, values, c.byref(c.c_double(1)),
          c.byref(c.c_float(1)), out, dims)
    print(f"sk={width} distinct_state={sorted(set(state))} expected=6 "
          f"wrong={sum(x != 6 for x in state)}/{len(state)}")

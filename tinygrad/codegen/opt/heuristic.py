import itertools
from tinygrad.codegen.opt import Opt, OptOps, KernelOptError
from tinygrad.helpers import getenv, DEBUG, prod, NOLOCALS, TC_OPT, TC_SELECT, USE_TC, AMX, IMAGE
from tinygrad.dtype import PtrDType, ImageDType, dtypes
from tinygrad.uop.ops import Ops, resolve, AxisType
from tinygrad.codegen.opt.postrange import Scheduler

AMD_DUALMV_EXACT_48_128_5120_FAMILY: tuple[int, int, int] = (48, 128, 5120)

def _contains_index(u) -> bool:
  return any(x.op is Ops.INDEX for x in u.toposort())

def _pick_divisor(size:int, choices:list[int]) -> int|None:
  return next((amt for amt in choices if size % amt == 0), None)

def _candidate_output_axes(k:Scheduler) -> list[int]:
  candidate_output_rngs = set(k._globalizable_rngs()) | {r for r in k.ranges_of(AxisType.GLOBAL) if r in k._output_rngs()}
  return [axis for axis in k.axes_of(AxisType.GLOBAL, AxisType.LOOP) if k.rngs[axis] in candidate_output_rngs]

def _quantized_uint8_buffer_axes(k:Scheduler) -> list[int]:
  return [idx for idx, buf in enumerate(k.bufs) if isinstance(buf.src[0].dtype, PtrDType) and buf.src[0].dtype.base.scalar() is dtypes.uint8]

def _dual_output_quantized_meta(k:Scheduler) -> dict[str, object] | None:
  output_axes = _candidate_output_axes(k)
  quantized_buf_axes = _quantized_uint8_buffer_axes(k)
  reduce_axes = k.axes_of(AxisType.GROUP_REDUCE, AxisType.REDUCE)
  if len(output_axes) != 2 or len(quantized_buf_axes) == 0 or len(reduce_axes) != 1: return None
  if not all(isinstance(k.full_shape[axis], int) for axis in [*output_axes, reduce_axes[0]]): return {"family_int": None}
  ordered_output_axes = sorted(output_axes, key=lambda axis: k.full_shape[axis])
  return {
    "output_axes": ordered_output_axes,
    "reduce_axes": reduce_axes,
    "small_axis": ordered_output_axes[0],
    "large_axis": ordered_output_axes[1],
    "reduce_axis": reduce_axes[0],
    "small_dim": k.full_shape[ordered_output_axes[0]],
    "large_dim": k.full_shape[ordered_output_axes[1]],
    "reduce_dim": k.full_shape[reduce_axes[0]],
    "family_int": (k.full_shape[ordered_output_axes[0]], k.full_shape[ordered_output_axes[1]], k.full_shape[reduce_axes[0]]),
  }

def _amd_dualmv_shape_hints(meta:dict[str, object] | None) -> dict[str, object]:
  family = meta.get("family_int") if meta is not None else None
  if family != AMD_DUALMV_EXACT_48_128_5120_FAMILY or getenv("AMD_DUALMV_EXACT_48_128_5120_DISABLE", 0) != 0:
    return {"enabled": False, "group": None, "local": None, "max_threads": None, "small_upcast": None, "large_upcast": None}
  exact_small_upcast = getenv("AMD_DUALMV_EXACT_48_128_5120_SMALL_UPCAST", 0)
  exact_large_upcast = getenv("AMD_DUALMV_EXACT_48_128_5120_LARGE_UPCAST", 0)
  return {
    "enabled": True,
    "group": 32,
    "local": 8,
    "max_threads": 256,
    "small_upcast": 2 if exact_small_upcast == 0 else int(exact_small_upcast),
    "large_upcast": 4 if exact_large_upcast == 0 else int(exact_large_upcast),
  }

def _amd_dualmv_policy(meta:dict[str, object] | None) -> dict[str, object]:
  if meta is None: return {"enabled": False}
  shape_hints = _amd_dualmv_shape_hints(meta)
  requested_enabled = getenv("AMD_DUALMV", 0) != 0
  generic_small_upcast = getenv("AMD_DUALMV_SMALL_UPCAST", 0)
  generic_large_upcast = getenv("AMD_DUALMV_LARGE_UPCAST", 0)
  if not requested_enabled and not shape_hints["enabled"]: return {"enabled": False}
  return {
    "enabled": True,
    "group": getenv("AMD_DUALMV_GROUP", shape_hints["group"] or 32),
    "local": getenv("AMD_DUALMV_LOCAL", shape_hints["local"] or 8),
    "max_threads": getenv("AMD_DUALMV_MAX_THREADS", shape_hints["max_threads"] or 256),
    "small_upcast": (int(generic_small_upcast) if generic_small_upcast != 0 else shape_hints["small_upcast"]),
    "large_upcast": (int(generic_large_upcast) if generic_large_upcast != 0 else shape_hints["large_upcast"]),
    "shape_default": shape_hints["enabled"] and not requested_enabled,
  }


def hand_coded_optimizations(k:Scheduler) -> Scheduler:
  # first try the tensor cores
  """ Attempts to apply a tensor core optimization to the kernel. If one exists and applies properly, return true, otherwise return false.
  Tensor cores are optimized instructions that matrix multiply-accumulate across a wave of threads: D(M, N) = A(M, K) * B(K, N) + C(M, N).

  Keyword arguments:
  use_tensor_cores -- controls how tensor cores are applied (default 1)
    0: will disable any tensor core matching
    1: enable tensor cores
    2: apply tensor core shape but don't use UOp.WMMA
  extra_opts -- additional Opt's to apply after the tensor core instead of the hand-coded additional Opt's (default None)
  tc_select -- specifies which tensor core(s) to use for optimization (default -1)
    -1: iterates through all available tensor cores in order and uses the first one that matches the requirements (dims and dtypes)
    [0-N]: uses only the n'th tensor core available; useful for search
  tc_opt -- controls which kinds of kernels may be eligible for tensor cores application (default 2 during BEAM, 0 otherwise)
    0: applies to only kernels with a single reduce axis and direct Ops.LOAD into Ops.MUL
    1: allows kernels with multiple reduce axes and also multiplication of Ops.CAST'd buffers
    2: allows kernels with M, N, K axes that are not multiples of the tensor core dimensions by applying padding those axes as needed
  """
  # NOTE: unless TC_OPT is > 0, we only trigger tensor cores if there's only one reduce axis
  if USE_TC > 0 and (len(k.axes_of(AxisType.GROUP_REDUCE, AxisType.REDUCE)) == 1 or (TC_OPT.value >= 1)):
    good_tc_opt = False
    tk = k.copy()
    try: # check TC first and apply hand-coded opts if successful
      rngs = tk.apply_opt(Opt(OptOps.TC, 0, (TC_SELECT.value, TC_OPT.value, USE_TC.value)))
      good_tc_opt = True
    except KernelOptError:
      pass
    # skip hand-coded TC opts if AMX, upcasting will make kernel slower
    if good_tc_opt and not AMX:
      if rngs is not None:
        for tc_dim in [1,0]: # attempt to upcast M and N
          szs = [sz for sz in [5,4,3,2] if rngs[tc_dim].src[0].divides(sz) is not None]
          if szs:
            # set it to the replaced range
            rngs[tc_dim] = tk.apply_opt(Opt(OptOps.UPCAST, tk.rngs.index(rngs[tc_dim]), szs[0]))[0]
        if (szs := [sz for sz in [4,2] if rngs[0].src[0].divides(sz) is not None]): # attempt to local N
          tk.apply_opt(Opt(OptOps.LOCAL, tk.rngs.index(rngs[0]), szs[0]))
      return tk

  # make a copy so it does not mutate the input
  k = k.copy()

  # upcast float4 images, this must be early so we don't accidentally add locals before the upcast
  if IMAGE:
    for buf_index,buf in enumerate(k.bufs):
      if isinstance(buf.src[0].dtype, PtrDType) and ImageDType.valid_dims(buf.src[0].dtype):
        # part of is_expanded
        unit_stride_axes_mul_4 = [k.rngs.index(c) for c in k.bufs[buf_index].src[1].get_idx().split_uop(Ops.ADD) if
          c.op is Ops.RANGE and (c.vmax+1)%4 == 0]
        if len(unit_stride_axes_mul_4):
          if (axis:=unit_stride_axes_mul_4[0]) in k.upcastable_dims:
            k.apply_opt(Opt(OptOps.UPCAST, axis, 4))
          elif axis in k.unrollable_dims:
            k.apply_opt(Opt(OptOps.UNROLL, k.unrollable_dims.index(axis), 4))

  # should use matvec - TODO: adjust/tune based on the wide vs tall/large vs small mat
  MV_BLOCKSIZE, MV_THREADS_PER_ROW, MV_ROWS_PER_THREAD = getenv("MV_BLOCKSIZE", 4), getenv("MV_THREADS_PER_ROW", 8), getenv("MV_ROWS_PER_THREAD", 4)
  if k.ren.has_local and getenv("MV",1) != 0 and (MV_BLOCKSIZE > 1 or MV_THREADS_PER_ROW > 1 or MV_ROWS_PER_THREAD > 1) and  \
    k.reduceop is not None and k.reduceop.arg[0] is Ops.ADD and len(k.full_shape) >= 2 and k.ren.has_shared and \
    (mulop:=k.reduceop.src[0]).op is Ops.MUL and mulop.src[0].op is Ops.INDEX and mulop.src[1].op is Ops.INDEX:
    idx0, idx1 = mulop.src[0].src[1].get_idx(), mulop.src[1].src[1].get_idx()
    if k.ranges_of(AxisType.REDUCE):
      first_reduce_rng = k.ranges_of(AxisType.REDUCE)[0]
      if any(u is first_reduce_rng for u in idx0.split_uop(Ops.ADD)) and all(r in idx1.ranges for r in idx0.ranges):
        for global_idx in k.axes_of(AxisType.GLOBAL):
          if first_reduce_rng.src[0].divides(MV_THREADS_PER_ROW) is not None and k.full_shape[global_idx]%(MV_BLOCKSIZE*MV_ROWS_PER_THREAD) == 0:
            if DEBUG >= 3:
              print(f"MATVEC: {k.full_shape=} {first_reduce_rng.render()} {MV_BLOCKSIZE=} {MV_THREADS_PER_ROW=} {MV_ROWS_PER_THREAD=}")
            try:
              if MV_THREADS_PER_ROW > 1: k.apply_opt(Opt(OptOps.GROUP, 0, MV_THREADS_PER_ROW))
            except KernelOptError: pass
            if MV_BLOCKSIZE > 1: k.apply_opt(Opt(OptOps.LOCAL, global_idx, MV_BLOCKSIZE))
            if MV_ROWS_PER_THREAD > 1: k.apply_opt(Opt(OptOps.UPCAST, global_idx, MV_ROWS_PER_THREAD))
            return k

  is_amd = k.ren is not None and k.ren.target.device == "AMD"
  dualmv_meta = _dual_output_quantized_meta(k) if is_amd else None
  dualmv_policy = _amd_dualmv_policy(dualmv_meta)
  if is_amd and dualmv_policy["enabled"] and k.ren.has_local and k.ren.has_shared and \
    k.reduceop is not None and k.reduceop.arg[0] is Ops.ADD and len(k.ranges_of(AxisType.REDUCE)) == 1:
    mulop = k.reduceop.src[0]
    while mulop.op is Ops.CAST: mulop = mulop.src[0]
    candidate_output_rngs = set(k._globalizable_rngs()) | {r for r in k.ranges_of(AxisType.GLOBAL) if r in k._output_rngs()}
    output_axes = [axis for axis in k.axes_of(AxisType.GLOBAL, AxisType.LOOP) if k.rngs[axis] in candidate_output_rngs]
    if mulop.op is Ops.MUL and len(output_axes) == 2 and all(_contains_index(src) for src in mulop.src):
      group_amt = dualmv_policy["group"]
      local_amt = dualmv_policy["local"]
      max_threads = dualmv_policy["max_threads"]
      reduce_rng = k.ranges_of(AxisType.REDUCE)[0]
      if all(isinstance(k.full_shape[axis], int) for axis in output_axes):
        output_axes = sorted(output_axes, key=lambda axis: k.full_shape[axis])
      else:
        output_axes = []
      if len(output_axes) == 2:
        small_axis, large_axis = output_axes
        small_candidates = [dualmv_policy["small_upcast"]] if dualmv_policy["small_upcast"] is not None else [2,3,4,6]
        large_candidates = [dualmv_policy["large_upcast"]] if dualmv_policy["large_upcast"] is not None else [4,2,8]
        small_upcast = _pick_divisor(k.full_shape[small_axis], small_candidates)
        large_upcast = _pick_divisor(k.full_shape[large_axis], large_candidates)
        large_post_upcast = None if large_upcast is None else k.full_shape[large_axis] // large_upcast
        if small_upcast is not None and large_upcast is not None and large_post_upcast is not None and \
          reduce_rng.src[0].divides(group_amt) is not None and large_post_upcast % local_amt == 0 and group_amt * local_amt <= max_threads:
          tk = k.copy()
          try:
            tk.apply_opt(Opt(OptOps.UPCAST, small_axis, small_upcast))
            tk.apply_opt(Opt(OptOps.UPCAST, large_axis, large_upcast))
            tk.apply_opt(Opt(OptOps.GROUP, 0, group_amt))
            tk.apply_opt(Opt(OptOps.LOCAL, large_axis, local_amt))
            return tk
          except KernelOptError:
            pass

  # are we grouping? (requires local shape support)
  if resolve(prod(k.output_shape[i] for i in k.upcastable_dims) <= (240 if NOLOCALS else 2048), False):
    for axis, sz in itertools.product((0, 1, 2), (16,)):
      try:
        k.apply_opt(Opt(OptOps.GROUPTOP, axis, sz))
        break
      except KernelOptError: pass

  # no more opt if we are grouping
  if k.group_for_reduces: return k

  # **** below this line need to be optional and benchmarked ****

  # if there are small dims with lots of valid masks, upcast them (they might be from Tensor.stack)
  to_upcast: list[int] = []
  # upcast leading axes first (hack-ish for winograd; we actually want to upcast masked axes with low stride first)
  for axis in k.upcastable_dims:
    # for Schedule, we check if the range is used in INDEX gates or WHERE gates
    is_masked = any(any(o is k.rngs[axis] for o in u.src[0].backward_slice) for u in k.ast.backward_slice if u.op is Ops.WHERE)
    if k.full_shape[axis] <= 7 and is_masked and prod(k.full_shape[j] for j in to_upcast) * k.full_shape[axis] <= 7 * 7:
      if DEBUG >= 4: print(f"upcasting masked axis : {axis}")
      to_upcast.append(axis)
  for axis in to_upcast[::-1]: k.apply_opt(Opt(OptOps.UPCAST, axis, 0))

  # potentially do more upcasts of non reduce axes based on a heuristic
  is_dsp = k.ren is not None and k.ren.target.device == "DSP"
  upcasted_axis: set[int] = set()
  while resolve(prod(k.output_shape[i] for i in k.upcastable_dims) >= 1024) and (k.upcast_size() < 32):
    xb_choices = []
    # consider all upcastable axes with 3 or 4 upcast (128 on the DSP)
    for axis, upcast_amount in itertools.product(k.upcastable_dims, ([128] if not len(upcasted_axis) else []) if is_dsp else [3,4]):
      # if we haven't upcasted it, it mods, and buffer has stride 0 on axis while having no stride 0 in the upcasted axis already
      if axis in upcasted_axis or k.full_shape[axis]%upcast_amount != 0: continue
      rng = k.rngs[axis]
      if any(rng not in b.src[1].get_idx().backward_slice and all(r2 in b.src[1].get_idx().backward_slice
          for r2 in k.ranges_of(AxisType.UPCAST, AxisType.UNROLL)) for b in k.bufs):
        num_strides, sum_strides = 0, 0
        for b in k.bufs:
          idx = b.src[1].get_idx()
          if rng in idx.backward_slice: num_strides += 1
          for c in idx.split_uop(Ops.ADD):
            if c is rng: sum_strides += 1
            if c.op is Ops.MUL and c.src[0] is rng and c.src[1].op is Ops.CONST: sum_strides += c.src[1].arg
            if c.op is Ops.MUL and c.src[1] is rng and c.src[0].op is Ops.CONST: sum_strides += c.src[0].arg
        xb_choices.append((num_strides, sum_strides, axis, upcast_amount))
    if xb_choices:
      xb_choices = sorted(xb_choices)
      if DEBUG >= 4: print(f"more upcast axis : {xb_choices}")
      k.apply_opt(Opt(OptOps.UPCAST, xb_choices[0][2], xb_choices[0][3]))
      upcasted_axis.add(xb_choices[0][2])
    else: break

  # if last reduce dim is small(ish), loop unroll the reduce
  # NOTE: this can fail on multireduce with mismatching dimensions, this is okay
  try:
    if k.unrollable_dims and (k.upcast_size() <= 4 or not k.axes_of(AxisType.UNROLL)) and (k.upcast_size() < 64):
      if (s:=k.full_shape[k.unrollable_dims[-1]]) <= 32:
        k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, 0))
        # if it's small, upcast a second reduce dimension too
        if k.unrollable_dims and s <= 3 and k.full_shape[k.unrollable_dims[-1]] <= 3:
          k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, 0))
      else:
        for splits in [4]:
          if k.full_shape[axis:=k.unrollable_dims[-1]]%splits == 0:
            k.apply_opt(Opt(OptOps.UNROLL, len(k.unrollable_dims)-1, splits))
            break
  except KernelOptError: pass

  # if nothing at all is upcasted and it's easy to, do an upcast
  for splits in [4]:
    if not k.upcasted and k.upcastable_dims and k.full_shape[k.upcastable_dims[-1]] % splits == 0:
      k.apply_opt(Opt(OptOps.UPCAST, k.upcastable_dims[-1], splits))

  # **** local groups ****

  if k.ren.has_local:
    if NOLOCALS:
      k.apply_opt(Opt(OptOps.NOLOCALS))
    else:
      # prioritize making expand axes local
      local_axis_ranking = [(any(k.rngs[axis] not in b.src[1].get_idx().backward_slice for b in k.bufs), axis) \
                              for axis in k.axes_of(AxisType.GLOBAL, AxisType.LOOP) if k.rngs[axis].src[0].op is Ops.CONST]
      to_local: list[tuple[int, int]] = []
      for _, axis in sorted(local_axis_ranking, key=lambda x: (-x[0], -x[1])):
        local_size = prod(sz for _, sz in to_local)
        local_sz: int|None = next((x for x in ([32] * (axis == 0) + [16,8,4,3,2]) if k.full_shape[axis] % x == 0 and local_size * x <= 128), None)
        if local_sz is not None: to_local.append((axis, local_sz))
      deleted_shape = 0
      for axis, local_sz in sorted(to_local[:3]):
        axis = axis - deleted_shape
        will_delete_shape = local_sz == k.full_shape[axis]
        k.apply_opt(Opt(OptOps.LOCAL, axis, local_sz))
        if will_delete_shape: deleted_shape += 1

  # **** threading ****

  if k.ren.has_threads and k.ren.global_max is not None:
    for threads in [32,16,12,8,6,5,4,3,2]:
      # Skip if too many threads. Heuristic: use about 128K ops per thread
      if threads > k.ren.global_max[0] or resolve(prod(k.full_shape) // (128 << 10) < threads): continue
      for axis in k.axes_of(AxisType.LOOP):
        if k.full_shape[axis] % threads == 0:
          try: k.apply_opt(Opt(OptOps.THREAD, axis, threads))
          except KernelOptError: pass
          break
      if k.applied_opts and k.applied_opts[-1].op is OptOps.THREAD: break

  return k

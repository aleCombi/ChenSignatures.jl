using LinearAlgebra
using StaticArrays


# ============================================================================
# Workspace Preallocation
# ============================================================================

"""
    SignatureWorkspace{T,D,M}

Preallocated workspace for computing path signatures without allocations.

This workspace contains scratch buffers used internally by the Horner update scheme.
Reusing a workspace across multiple signature computations eliminates memory allocations
in the hot path, which is beneficial for batch processing or moving window applications.

# Type Parameters
- `T`: Element type (e.g., `Float64`, `Float32`)
- `D`: Path dimension (number of coordinates per point)
- `M`: Truncation level (maximum signature level to compute)

# Fields
- `B1::Vector{T}`: First scratch buffer of length `D^(M-1)`
- `B2::Vector{T}`: Second scratch buffer of length `D^(M-1)`

# Example
```julia
# Create workspace for dimension 3, level 4
ws = SignatureWorkspace{Float64, 3, 4}()

# Reuse workspace for multiple paths
for path in paths
    out = Tensor{Float64, 3, 4}()
    ChenSignatures.signature_path!(out, path, ws)
    # process out...
end
```

`signature_path!` is not exported; the saving over [`sig`](@ref) is a fixed ~0.4 μs
of allocation per call, so this only matters for very short paths in tight loops.

See also: [`signature_path!`](@ref)
"""
struct SignatureWorkspace{T,D,M}
    B1::Vector{T}
    B2::Vector{T}
end

"""
    SignatureWorkspace{T,D,M}()

Create a preallocated workspace for signature computation.

Allocates scratch buffers of size `D^(M-1)` for the Horner update scheme.
"""
function SignatureWorkspace{T,D,M}() where {T,D,M}
    max_len = M > 1 ? D^(M-1) : 1
    return SignatureWorkspace{T,D,M}(
        Vector{T}(undef, max_len),
        Vector{T}(undef, max_len)
    )
end

# ============================================================================
# Public API Functions
# ============================================================================

"""
    sig(path::AbstractMatrix, m::Int) -> Vector

Compute the truncated path signature up to level `m`.

The path signature is a graded feature vector that characterizes the path's geometry.
It consists of iterated integrals computed recursively using Chen's identity.

# Arguments
- `path::AbstractMatrix{T}`: `N×d` matrix where `N ≥ 2` is the number of points and
  `d ≥ 1` is the dimension. Each row represents a point in d-dimensional space.
- `m::Int`: Truncation level (`m ≥ 1`). The signature will include levels 1 through `m`.

# Returns
- `Vector{T}`: Flattened coefficient vector of length `d + d² + ... + dᵐ` containing
  signature coefficients ordered by level (all level-1 terms, then level-2, etc.).

# Computational Complexity
- Time: O(N · dᵐ⁺¹) where N is path length
- Space: O(dᵐ⁺¹) for signature storage

# Examples
```julia
# 2D path with 100 points, signature up to level 3
path = randn(100, 2)
s = sig(path, 3)
length(s)  # 2 + 4 + 8 = 14

# 3D path, level 4
path = randn(50, 3)
s = sig(path, 4)
length(s)  # 3 + 9 + 27 + 81 = 120
```

# Notes
- For log-signature (more compact representation), see [`logsig`](@ref).

# References
K.T. Chen (1957). "Integration of paths, geometric invariants and a generalized
Baker-Hausdorff formula."

See also: [`logsig`](@ref), [`prepare`](@ref), [`signature_path!`](@ref)
"""
function sig(path::AbstractMatrix{T}, m::Int) where T
    N, D = size(path)

    # Input validation
    N >= 2 || throw(ArgumentError("Path must have at least 2 points, got N=$N"))
    D >= 1 || throw(ArgumentError("Path dimension must be at least 1, got D=$D"))
    m >= 1 || throw(ArgumentError("Signature level must be at least 1, got m=$m"))

    _ps_ok(T, D, m) && return _sig_ps_single(path, Val(D), Val(m))
    out = Tensor{T, D, m}()
    signature_path!(out, path)
    return _flatten_tensor(out)
end

# ============================================================================
# Lower-level API (for advanced users)
# ============================================================================

"""
    signature_path(::Type{Tensor{T}}, path, m::Int) -> Tensor{T,D,m}

Compute path signature and return as a `Tensor` (not flattened).

This is a lower-level function that returns the signature in tensor form rather than
as a flattened vector. Most users should use [`sig`](@ref) instead.

# Arguments
- `::Type{Tensor{T}}`: Element type for the output tensor
- `path`: Path as `AbstractMatrix{T}` or `AbstractVector{SVector{D,T}}`
- `m::Int`: Truncation level

# Returns
- `Tensor{T,D,m}`: Signature tensor with graded structure preserved

See also: [`sig`](@ref), [`signature_path!`](@ref)
"""
function signature_path(::Type{Tensor{T}}, path, m::Int) where T
    D = _get_dim(path)
    out = Tensor{T, D, m}()
    signature_path!(out, path)
    return out
end

_get_dim(path::AbstractMatrix) = size(path, 2)
_get_dim(path::AbstractVector{SVector{D, T}}) where {D, T} = D

"""
    signature_path!(out::Tensor{T,D,M}, path) -> Tensor{T,D,M}
    signature_path!(out::Tensor{T,D,M}, path, workspace::SignatureWorkspace{T,D,M}) -> Tensor{T,D,M}

Compute path signature in-place with optional workspace preallocation.

# Arguments
- `out::Tensor{T,D,M}`: Preallocated output tensor (will be overwritten)
- `path`: Path as `N×D` matrix or vector of `SVector{D,T}`
- `workspace::SignatureWorkspace{T,D,M}` (optional): Preallocated scratch buffers

# Returns
- The modified `out` tensor containing the signature

# Performance Notes
- **Without workspace**: Allocates `O(D^(M-1))` scratch space each call. Convenient for
  single computations but inefficient for repeated calls.
- **With workspace**: Zero-allocation hot path. Use this for batch processing, moving
  windows, or any scenario with repeated signature computations.

# Examples
```julia
# Simple usage (allocates internally)
path = randn(100, 3)
out = Tensor{Float64, 3, 4}()
signature_path!(out, path)

# High-performance usage (zero allocation)
ws = SignatureWorkspace{Float64, 3, 4}()
for path in paths
    signature_path!(out, path, ws)  # No allocations in hot path
    # process out...
end
```

See also: [`SignatureWorkspace`](@ref), [`sig`](@ref)
"""
function signature_path! end

# Allocating version (for user convenience)
# Simple wrappers that create workspace and delegate to the 3-arg version
function signature_path!(out::Tensor{T,D,M}, path::AbstractMatrix{T}) where {T,D,M}
    ws = SignatureWorkspace{T,D,M}()
    return signature_path!(out, path, ws)
end

function signature_path!(out::Tensor{T,D,M}, path::AbstractVector{SVector{D,T}}) where {T,D,M}
    ws = SignatureWorkspace{T,D,M}()
    return signature_path!(out, path, ws)
end

# Workspace-based versions (zero allocation hot path)
function signature_path!(
    out::Tensor{T,D,M},
    path::AbstractMatrix{T},
    ws::SignatureWorkspace{T,D,M}
) where {T,D,M}
    N = size(path, 1)
    N >= 2 || throw(ArgumentError("Path must have at least 2 points, got N=$N"))

    _reset_tensor!(out)

    @inbounds for i in 1:N-1
        val = ntuple(j -> path[i+1, j] - path[i, j], Val(D))
        z = SVector{D, T}(val)
        update_signature_horner!(out, z, ws.B1, ws.B2)
    end
    return out
end

function signature_path!(
    out::Tensor{T,D,M},
    path::AbstractVector{SVector{D,T}},
    ws::SignatureWorkspace{T,D,M}
) where {T,D,M}
    N = length(path)
    N >= 2 || throw(ArgumentError("Path must have at least 2 points, got N=$N"))

    _reset_tensor!(out)

    @inbounds for i in 1:N-1
        z = path[i+1] - path[i]
        update_signature_horner!(out, z, ws.B1, ws.B2)
    end
    return out
end

# ============================================================================
# Batch Processing via Multiple Dispatch
# ============================================================================

"""
    sig(paths::AbstractArray{T,3}, m::Int; threaded::Bool=true) -> Matrix{T}

Compute truncated path signatures for a batch of paths.

# Arguments
- `paths::AbstractArray{T,3}`: `N×D×B` array where:
  - `N ≥ 2`: number of time points per path
  - `D ≥ 1`: spatial dimension
  - `B ≥ 1`: batch size (number of paths)
- `m::Int`: Truncation level (`m ≥ 1`)
- `threaded::Bool=true`: Use multi-threading when `true`

# Returns
- `Matrix{T}`: `S×B` matrix where `S = d + d² + ... + dᵐ` (signature length)
  and each column `result[:, i]` contains the signature of `paths[:, :, i]`

# Computational Complexity
- Time: O(B · N · dᵐ⁺¹) where B is batch size, N is path length
- Space: O(B · dᵐ⁺¹) for output storage
- Threading: Near-linear speedup with number of threads for large batches

# Examples
```julia
# Batch of 100 paths, each with 50 time points in 3D space
paths = randn(50, 3, 100)
sigs = sig(paths, 4)  # Returns 120×100 matrix
size(sigs)  # (120, 100)

# Access signature of the 5th path
sig_5 = sigs[:, 5]

# Disable threading for small batches
sigs = sig(paths, 4; threaded=false)
```

# Performance Notes
- For `Float32`/`Float64` paths of small dimension (d ≤ 10 for Float64, d ≤ 16 for
  Float32), several paths are computed at once, one per SIMD lane, in the forward
  pass and in the gradient.
- With `threaded=true` (default) the batch is split over `Threads.nthreads()` tasks.
  Threading overhead may not be worth it for very small batches (B < 10).

See also: [`sig`](@ref), [`logsig`](@ref), [`SignatureWorkspace`](@ref)
"""
function sig(paths::AbstractArray{T,3}, m::Int; threaded::Bool=true) where T
    N, D, B = size(paths)

    # Input validation
    N >= 2 || throw(ArgumentError("Paths must have at least 2 points, got N=$N"))
    D >= 1 || throw(ArgumentError("Path dimension must be at least 1, got D=$D"))
    m >= 1 || throw(ArgumentError("Signature level must be at least 1, got m=$m"))
    B >= 1 || throw(ArgumentError("Batch size must be at least 1, got B=$B"))

    # Compute signature length
    sig_len = sum(D^k for k in 1:m)
    result = Matrix{T}(undef, sig_len, B)

    W = _lane_plan(T, D, B, threaded)
    if _ps_batch_ok(T, D, m, W)
        _sig_batch_ps!(result, paths, Val(D), Val(m), threaded)
    elseif W > 0
        _sig_batch_lanes!(result, paths, Val(D), Val(m), Val(W), threaded)
    else
        _sig_batch_scalar!(result, paths, Val(D), Val(m), threaded)
    end

    return result
end


"""
    rolling_sig(path::AbstractMatrix, m::Int, window_size::Int; stride::Int=1, threaded::Bool=true) -> Matrix

Compute truncated path signatures over rolling windows of a time series path using the batched `sig` kernel.

# Arguments
- `path::AbstractMatrix{T}`: `N×d` matrix (`N ≥ 2`, `d ≥ 1`).
- `m::Int`: Truncation level (`m ≥ 1`).
- `window_size::Int`: Points per window (`2 ≤ window_size ≤ N`).
- `stride::Int=1`: Step between consecutive windows.
- `threaded::Bool=true`: Use the threaded batched `sig` implementation.

# Returns
- `Matrix{T}` with shape `(d + d^2 + … + d^m, num_windows)` where `num_windows = div(N - window_size, stride) + 1`.

# Notes
- Windows are aligned from the start; if (N - window_size) is not divisible by stride,
  trailing points are dropped rather than forcing a partial window at the end.
"""
function rolling_sig(
    path::AbstractMatrix{T},
    m::Int,
    window_size::Int;
    stride::Int = 1,
    threaded::Bool = true,
) where T
    N, D = size(path)

    # Validation
    N >= 2 || throw(ArgumentError("Path must have at least 2 points, got N=$N"))
    D >= 1 || throw(ArgumentError("Path dimension must be at least 1, got D=$D"))
    m >= 1 || throw(ArgumentError("Signature level must be at least 1, got m=$m"))
    window_size >= 2 || throw(ArgumentError("Window size must be at least 2, got window_size=$window_size"))
    window_size <= N || throw(ArgumentError("Window size ($window_size) cannot exceed path length ($N)"))
    stride >= 1 || throw(ArgumentError("Stride must be at least 1, got stride=$stride"))

    num_windows = div(N - window_size, stride) + 1

    # Build a 3D batch of windows and reuse the batched sig implementation
    windows = Array{T}(undef, window_size, D, num_windows)
    for i in 1:num_windows
        start_idx = 1 + (i - 1) * stride
        end_idx = start_idx + window_size - 1
        @views windows[:, :, i] .= path[start_idx:end_idx, :]
    end

    return sig(windows, m; threaded=threaded)
end

# ============================================================================
# Internal Helper Functions
# ============================================================================

@inline function _reset_tensor!(out::Tensor{T}) where T
    fill!(out.coeffs, zero(T))
    ChenSignatures._write_unit!(out)
end

@inline function _alloc_scratch(::Type{T}, D::Int, M::Int) where T
    max_len = M > 1 ? D^(M-1) : 1
    return Vector{T}(undef, max_len), Vector{T}(undef, max_len)
end

function _flatten_tensor(t::Tensor{T,D,M}) where {T,D,M}
    total_len = t.offsets[end] - t.offsets[2] 
    out = Vector{T}(undef, total_len)
    
    current_idx = 1
    for k in 1:M
        start_offset = t.offsets[k+1]
        len = D^k
        copyto!(out, current_idx, t.coeffs, start_offset + 1, len)
        current_idx += len
    end
    return out
end

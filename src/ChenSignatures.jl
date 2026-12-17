module ChenSignatures

using StaticArrays
using LinearAlgebra

abstract type AbstractTensor{T} end

include("generic_ops.jl")
include("sparse_tensors.jl")
include("dense_tensors.jl")
include("conversions.jl")
include("signatures.jl")
include("sig_lanes.jl")
include("backward.jl")
include("sig_legendre.jl")
include("logsig.jl")
include("words.jl")
include("augmentations.jl")
include("kernels.jl")
include("kernel_batch.jl")

using ChainRulesCore
include("chain_rules.jl")
include("python_api.jl")
include("precompile.jl")

# ============================================================================
# Public API Exports
# ============================================================================
#
# Primary user-facing functions for computing path signatures:
export sig          # Compute truncated path signature (returns flattened vector)
export logsig       # Compute log-signature projected onto Lyndon basis
export prepare      # Precompute Lyndon basis for log-signature computations
export rolling_sig  # Compute signatures over rolling windows of a time series path
export sig_words, sig_index, logsig_words  # Word labels of sig / logsig coordinates
export time_augment # Add time as first coordinate
export lead_lag     # Lead–lag transform (2N-1, 2D)
export sig_time, sig_leadlag
export logsig_time, logsig_leadlag
export sig_kernel, sig_gram  # Signature kernels (PDE and truncated) and Gram matrices
export StaticKernel, LinearKernel, RBFKernel  # Static kernels lifted into sig_kernel
#
# Core types and lower-level API:
export Tensor              # Dense tensor algebra representation
export signature_path      # Lower-level signature computation (returns Tensor)
export SignatureWorkspace  # Preallocated workspace for zero-allocation hot paths
export BasisCache          # Cached Lyndon basis data for logsig

# Note: SparseTensor, Word, shuffle_product and the Lyndon-basis helpers in
# logsig.jl are internal implementation details and not exported.
# Advanced users can access them via ChenSignatures.SparseTensor, etc.

end

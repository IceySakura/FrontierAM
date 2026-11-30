using ExponentialUtilities
using LinearAlgebra
using SparseArrays

function metadata_number(header::String, name::String)
    match_result = match(Regex("\"" * name * "\"\\s*:\\s*([-+0-9.eE]+)"), header)
    match_result === nothing && error("missing protocol field: $name")
    return match_result.captures[1]
end

function read_header()
    read(stdin, 8) == codeunits("FAMEXP2\n") || error("bad protocol magic")
    json_length = Int(ltoh(read(stdin, UInt32)))
    header = String(read(stdin, json_length))
    n = parse(Int, metadata_number(header, "n"))
    nnz = parse(Int, metadata_number(header, "nnz"))
    requests = parse(Int, metadata_number(header, "requests"))
    t = parse(Float64, metadata_number(header, "t"))
    rtol = parse(Float64, metadata_number(header, "rtol"))

    colptr_u64 = Vector{UInt64}(undef, n + 1)
    rowval_u32 = Vector{UInt32}(undef, nnz)
    values = Vector{Float64}(undef, nnz)
    read!(stdin, colptr_u64)
    read!(stdin, rowval_u32)
    read!(stdin, values)

    colptr = Vector{Int}(undef, n + 1)
    rowval = Vector{Int}(undef, nnz)
    @inbounds for i in eachindex(colptr)
        colptr[i] = Int(colptr_u64[i]) + 1
    end
    @inbounds for i in eachindex(rowval)
        rowval[i] = Int(rowval_u32[i]) + 1
        values[i] = -values[i]
    end
    A = SparseMatrixCSC(n, n, colptr, rowval, values)
    return n, nnz, requests, t, rtol, A
end

function select_exputils_params(n::Int, eta::Float64, rtol::Float64)
    # Calibrated on all 72 public cases (see SELECTION.md, CALIBRATION.md):
    # tol_multiplier = 1e-6 is retained across all precisions (looser multipliers failed
    # accuracy/margin on stiff cases); Krylov basis m is adapted to dimensionless
    # stiffness eta = t * ||L||_inf and precision (avoiding both overshooting matvecs
    # at low stiffness and Lanczos loss-of-orthogonality at m = 256 on stiff p10).
    mult = 1.0e-6
    if eta <= 1.0
        m = 15
    elseif eta <= 20.0
        m = 24
    elseif eta <= 1500.0
        m = 48
    else
        m = (n >= 20_000) ? ((rtol >= 1.0e-8 && rtol < 1.0e-5) ? 180 : 150) : 60
    end
    return min(m, n), mult
end

function main()
    mult_override = length(ARGS) >= 1 ? parse(Float64, ARGS[1]) : 0.0
    m_override = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0

    write(stdout, "READY\n")
    flush(stdout)

    n, nonzeros, requests, t, rtol, A = read_header()
    B = Matrix{Float64}(undef, n, 2)
    y = Vector{Float64}(undef, n)

    if iszero(t)
        for _ in 1:requests
            read!(stdin, @view(B[:, 1]))
            read!(stdin, @view(B[:, 2]))
            copyto!(y, @view(B[:, 1]))
            write(stdout, y)
            flush(stdout)
        end
        return
    end

    operator_norm = opnorm(A, Inf)
    if iszero(operator_norm)
        for _ in 1:requests
            read!(stdin, @view(B[:, 1]))
            read!(stdin, @view(B[:, 2]))
            @. y = B[:, 1] + t * B[:, 2]
            write(stdout, y)
            flush(stdout)
        end
        return
    end

    if n == 1
        a = A[1, 1]
        exponential = exp(t * a)
        phi_integral = expm1(t * a) / a
        for _ in 1:requests
            read!(stdin, @view(B[:, 1]))
            read!(stdin, @view(B[:, 2]))
            y[1] = exponential * B[1, 1] + phi_integral * B[1, 2]
            write(stdout, y)
            flush(stdout)
        end
        return
    end

    eta = t * operator_norm
    krylov_dimension, multiplier = select_exputils_params(n, eta, rtol)
    if mult_override > 0.0
        multiplier = mult_override
    end
    if m_override > 0
        krylov_dimension = min(m_override, n)
    end
    caches = ExponentialUtilities._phiv_timestep_caches(@view(B[:, 1]), krylov_dimension, 1)
    internal_tol = multiplier * rtol
    for _ in 1:requests
        read!(stdin, @view(B[:, 1]))
        read!(stdin, @view(B[:, 2]))
        phiv_timestep!(
            y, t, A, B; adaptive = true, tol = internal_tol,
            m = krylov_dimension, opnorm = operator_norm, ishermitian = true,
            NA = nonzeros, caches = caches
        )
        write(stdout, y)
        flush(stdout)
    end
end

main()

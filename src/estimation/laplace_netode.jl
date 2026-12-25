# Outer Laplace/FOCEI gradient of an ODE model whose right-hand side calls built-in networks (FFNN).
# Forward mode carries every weight through the solve. Here one augmented solve per individual gives the
# states u and S = ∂u/∂s for all scalars s that carry outer partials:
#   weights w:              S' = A S + B G,  A = ∂f/∂u, B = ∂f/∂(network outputs), G = ∂(outputs)/∂w
#                           from one backward pass through the network per output,
#   other DE parameters q:  S' = A S + ∂f/∂q,        initial values:  S' = A S, S(t0) = unit vector,
# in the arithmetic of the random-effects duals D0 (value, ∂/∂b; for Laplace also ∂²/∂b²). The formulas
# are then differentiated in the states that they read instead of the weights (like the split over
# network outputs, #406), and S maps these derivatives to the weights.
# What is not covered takes the usual route: `_ns_onepass` returns `nothing`.

# fewest weights for this route, from the measured crossover (13 to 19 weights, 1 and 2 states)
const _NS_MIN_WEIGHTS = 16
# partials per pass over the formulas: one size for all batches, so they share the compiled code
const _NS_CHUNK = 12

struct _TagNS end       # states, network outputs and other parameters in the right-hand side
struct _TagNSAct end    # derivative of an activation
struct _TagNSX end      # Laplace: outer level of the pass over the formulas

# a dual number as the tuple of its Float64 components, and back
@inline _nc(::Type{D}) where {D} = sizeof(D) ÷ sizeof(Float64)
@inline _cmp(x::D) where {D} = reinterpret(NTuple{_nc(D), Float64}, x)
@inline _uncmp(::Type{D}, c::NTuple{C, Float64}) where {D, C} = reinterpret(D, c)
@inline _row(::Type{D}, M, i) where {D} = _uncmp(D, ntuple(c -> @inbounds(M[i, c]), Val(_nc(D))))
@inline function _setrow!(M, i, x::D) where {D}
    v = _cmp(x)
    @inbounds for c in 1:_nc(D)
        M[i, c] = v[c]
    end
    return nothing
end

# (a, b, c): component a times component b adds to component c in a product of two D numbers
_prod_table(::Type{Float64}) = [(1, 1, 1)]
function _prod_table(::Type{ForwardDiff.Dual{T, V, N}}) where {T, V, N}
    C = _nc(V)
    out = NTuple{3, Int}[]
    for l1 in 0:N, l2 in 0:N
        l1 > 0 && l2 > 0 && continue
        for (a, b, c) in _prod_table(V)
            push!(out, (l1 * C + a, l2 * C + b, (l1 + l2) * C + c))
        end
    end
    return out
end

# value and derivative of an activation; tanh with one evaluation per call
@inline function _act_d(f::F, z) where {F}
    r = f(ForwardDiff.Dual{_TagNSAct}(z, one(z)))
    return ForwardDiff.value(r), ForwardDiff.partials(r, 1)
end
@inline _act_d(::typeof(identity), z) = (z, one(z))
@inline _act_d(::typeof(tanh), z) = (h = _tanh1(z); (h, 1 - h * h))
@inline _tanh1(z::Float64) = tanh(z)
@inline function _tanh1(z::ForwardDiff.Dual{T}) where {T}
    h = _tanh1(ForwardDiff.value(z))
    return ForwardDiff.Dual{T}(h, (1 - h * h) * ForwardDiff.partials(z))
end

# `f` with a built-in network replaced by mk(network). A softmax couples the outputs: such a network
# stays as it is and its weights count as ordinary parameters, like those of other packages.
_ns_replace(mk, f) = f
_ns_replace(mk, f::FFNN) = mk(f)
_ns_replace(mk, f::FFNN{<:Any, _FFNNSoftmax}) = f
_ns_replace(mk, f::_ScaledInputs) = _ScaledInputs(_ns_replace(mk, f.f), f.center, f.scale)
_ns_hasnet(f) = _ns_replace(Returns(nothing), f) !== f

# logs the network calls: first position of the weights in p (0: not a part of p), weights, outputs
struct _NetProbe{N}
    net::N
    log::Vector{NTuple{3, Int}}
end
function (q::_NetProbe)(x, θ)
    push!(q.log, (_ns_first(θ), _ffnn_nparams(q.net), last(q.net.sizes)))
    return q.net(x, θ)
end
_ns_first(θ::SubArray) = first(parentindices(θ)[1])
_ns_first(θ) = 0

struct _NSBuf
    ny::Base.RefValue{Int}         # network outputs so far in this call of the right-hand side
    known::Base.RefValue{Bool}     # false after a network call that the probe did not see
    G::Vector{Matrix{Float64}}     # per network output: ∂output/∂weights, weights x components
    col::Vector{Int}               # per network output: column of S before its first weight
    colof::Dict{Int, Int}          # first position of a network's weights in p -> that column
end

# network call inside the augmented right-hand side: value, chain rule in x, one unit seed per output
struct _NetTape{D0, K, N}
    net::N
    buf::_NSBuf
    nu::Int
    h::Vector{Matrix{Float64}}     # layer inputs/outputs, units x components
    d::Vector{Matrix{Float64}}     # activation derivatives
    δ::Vector{Matrix{Float64}}     # adjoints of the pre-activations
    ε::Vector{Matrix{Float64}}     # adjoints of the layer inputs
    tri::Vector{NTuple{3, Int}}
    w::Vector{Float64}             # all weights by position in p (other positions unused)
end
function _NetTape{D0, K}(net::N, buf, nu, w) where {D0, K, N}
    s = net.sizes
    C = _nc(D0)
    return _NetTape{D0, K, N}(
        net, buf, nu, [zeros(n, C) for n in s], [zeros(n, C) for n in s[2:end]],
        [zeros(n, C) for n in s[2:end]], [zeros(n, C) for n in s[1:(end - 1)]], _prod_table(D0), w
    )
end
@inline _d0(::Type{D0}, x::ForwardDiff.Dual{_TagNS}) where {D0} = ForwardDiff.value(x)::D0
@inline _d0(::Type{D0}, x::Real) where {D0} = D0(x)
@inline _dpart(::Type{D0}, x::ForwardDiff.Dual{_TagNS}, k) where {D0} = ForwardDiff.partials(x, k)::D0
@inline _dpart(::Type{D0}, x::Real, k) where {D0} = zero(D0)

function (τ::_NetTape{D0, K})(x::AbstractVector, θ) where {D0, K}
    s = τ.net.sizes
    L = length(s) - 1
    C = _nc(D0)
    w = τ.w
    buf = τ.buf
    p0, np = _ns_first(θ), _ffnn_nparams(τ.net)
    ys = buf.ny[] .+ (1:s[end])
    out = Vector{ForwardDiff.Dual{_TagNS, D0, K}}(undef, s[end])
    if length(x) != s[1] || !haskey(buf.colof, p0) || last(ys) > length(buf.G) || any(k -> size(buf.G[k], 1) != np, ys)
        buf.known[] = false
        return fill!(out, D0(NaN))
    end
    for k in 1:s[1]
        _setrow!(τ.h[1], k, _d0(D0, x[k]))
    end
    off = p0 - 1
    for l in 1:L
        n_in, n_out = s[l], s[l + 1]
        hin, z, d = τ.h[l], τ.h[l + 1], τ.d[l]
        ob = off + n_in * n_out
        @inbounds for c in 1:C
            if n_out == 1
                acc = c == 1 ? w[ob + 1] : 0.0
                @simd for k in 1:n_in
                    acc += w[off + k] * hin[k, c]
                end
                z[1, c] = acc
            else
                @simd for j in 1:n_out
                    z[j, c] = c == 1 ? w[ob + j] : 0.0
                end
                for k in 1:n_in
                    y = hin[k, c]
                    y == 0 && continue
                    o = off + (k - 1) * n_out
                    @simd for j in 1:n_out
                        z[j, c] += w[o + j] * y
                    end
                end
            end
        end
        if l == L
            _act_layer!(τ.net.output_activation, D0, z, d)
        else
            _act_layer!(τ.net.activation, D0, z, d)
        end
        off = ob + n_out
    end
    for o in 1:s[end]
        ky = ys[o]
        buf.col[ky] = buf.colof[p0]
        _net_back!(τ, o, off, buf.G[ky])
        ε = τ.ε[1]
        pr = ntuple(Val(K)) do k
            acc = k == τ.nu + ky ? one(D0) : zero(D0)
            for i in 1:s[1]
                acc += _row(D0, ε, i) * _dpart(D0, x[i], k)
            end
            acc
        end
        out[o] = ForwardDiff.Dual{_TagNS}(_row(D0, τ.h[L + 1], o), ForwardDiff.Partials(pr))
    end
    buf.ny[] = last(ys)
    return out
end
# `convert`: an activation can return a constant
@inline function _act_layer!(f::F, ::Type{D0}, z, d) where {F, D0}
    for j in axes(z, 1)
        a, da = _act_d(f, _row(D0, z, j))
        _setrow!(z, j, convert(D0, a))
        _setrow!(d, j, convert(D0, da))
    end
    return nothing
end

# backward pass for output o: G = ∂(output o)/∂(weights), ε[1] = ∂(output o)/∂(inputs)
function _net_back!(τ::_NetTape{D0}, o, off_end, G) where {D0}
    s = τ.net.sizes
    L = length(s) - 1
    C = _nc(D0)
    w = τ.w
    off = off_end
    fill!(τ.δ[L], 0.0)
    @inbounds for c in 1:C
        τ.δ[L][o, c] = τ.d[L][o, c]
    end
    fill!(G, 0.0)
    shift = off_end - size(G, 1)
    @inbounds for l in L:-1:1
        n_in, n_out = s[l], s[l + 1]
        off -= n_out * (n_in + 1)
        g0 = off - shift
        δ, h, ε = τ.δ[l], τ.h[l], τ.ε[l]
        for c in 1:C
            @simd for j in 1:n_out
                G[g0 + n_in * n_out + j, c] = δ[j, c]
            end
        end
        for (a, b, c) in τ.tri
            if n_out == 1
                f = δ[1, a]
                @simd for k in 1:n_in
                    G[g0 + k, c] += f * h[k, b]
                end
            else
                for k in 1:n_in
                    f = h[k, b]
                    f == 0 && continue
                    q = g0 + (k - 1) * n_out
                    @simd for j in 1:n_out
                        G[q + j, c] += f * δ[j, a]
                    end
                end
            end
        end
        for c in 1:C
            if n_out == 1
                f = δ[1, c]
                @simd for k in 1:n_in
                    ε[k, c] = w[off + k] * f
                end
            else
                for k in 1:n_in
                    acc = 0.0
                    q = off + (k - 1) * n_out
                    @simd for j in 1:n_out
                        acc += w[q + j] * δ[j, c]
                    end
                    ε[k, c] = acc
                end
            end
        end
        if l > 1
            δp, d = τ.δ[l - 1], τ.d[l - 1]
            fill!(δp, 0.0)
            for (a, b, c) in τ.tri
                @simd for k in 1:n_in
                    δp[k, c] += ε[k, a] * d[k, b]
                end
            end
        end
    end
    return nothing
end

# Augmented right-hand side. State vector: component c of the D0 numbers in block c,
# [u (nu); ∂u_1/∂s (ncol); ∂u_2/∂s; ...]. A dose adds to the value of u only, as it should.
struct _NSRHS{F, D0, K}
    f!::F
    p::Vector{ForwardDiff.Dual{_TagNS, D0, K}}
    u::Vector{ForwardDiff.Dual{_TagNS, D0, K}}
    du::Vector{ForwardDiff.Dual{_TagNS, D0, K}}
    buf::_NSBuf
    ncol::Int
    qcol::Vector{Int}              # columns of the seeded other parameters
    tri::Vector{NTuple{3, Int}}
end
function (r::_NSRHS{F, D0, K})(dU, U, _, t) where {F, D0, K}
    nu, ncol, C = length(r.u), r.ncol, _nc(D0)
    L = nu * (1 + ncol)
    ny = length(r.buf.G)
    @inbounds for i in 1:nu
        r.u[i] = ForwardDiff.Dual{_TagNS}(_ns_at(D0, U, L, i), _ns_unit(D0, i, Val(K)))
    end
    r.buf.ny[] = 0
    r.f!(r.du, r.u, r.p, t)
    fill!(dU, 0.0)
    @inbounds for i in 1:nu
        dui = r.du[i]
        v = _cmp(ForwardDiff.value(dui)::D0)
        for c in 1:C
            dU[(c - 1) * L + i] = v[c]
        end
        oi = nu + (i - 1) * ncol
        for k in 1:nu
            A = _cmp(ForwardDiff.partials(dui, k)::D0)
            ok = nu + (k - 1) * ncol
            for (a, b, c) in r.tri
                f = A[a]
                f == 0 && continue
                x, y = (c - 1) * L + oi, (b - 1) * L + ok
                @simd ivdep for j in 1:ncol
                    dU[x + j] += f * U[y + j]
                end
            end
        end
        for κ in 1:r.buf.ny[]
            B = _cmp(ForwardDiff.partials(dui, nu + κ)::D0)
            G = r.buf.G[κ]
            for (a, b, c) in r.tri
                f = B[a]
                f == 0 && continue
                x = (c - 1) * L + oi + r.buf.col[κ]
                @simd ivdep for j in axes(G, 1)
                    dU[x + j] += f * G[j, b]
                end
            end
        end
        for q in eachindex(r.qcol)
            Q = _cmp(ForwardDiff.partials(dui, nu + ny + q)::D0)
            for c in 1:C
                dU[(c - 1) * L + oi + r.qcol[q]] += Q[c]
            end
        end
    end
    return nothing
end
# number at position j of each component block (length L) of U
@inline _ns_at(::Type{D0}, U, L, j) where {D0} =
    _uncmp(D0, ntuple(c -> @inbounds(U[(c - 1) * L + j]), Val(_nc(D0))))
@inline _ns_unit(::Type{D0}, i, ::Val{K}) where {D0, K} =
    ForwardDiff.Partials(ntuple(k -> k == i ? one(D0) : zero(D0), Val(K)))

# one individual: values of (u0, p) in D0 arithmetic, augmented solution, states read by the formulas
mutable struct _NSStore
    args::Any
    vals::Any
    nu::Int
    sol::Any                             # nothing: the solve failed
    nact::Int                            # columns of S besides the weights
    reads::Vector{Tuple{Int, Float64}}   # (state, time)
    ridx::Dict{Tuple{Int, Float64}, Int}
    r0::Int                              # reads of the individuals before it in the batch
end
# state of the route, kept in the likelihood cache
mutable struct _NSCtx
    mode::Symbol                         # :off, :capture (augmented solves), :read (outer pass)
    ok::Bool
    worked::Bool
    slots::Any                           # networks of the right-hand side; nothing: not known yet, missing: not covered
    wθ::Vector{Int}                      # positions of the weights in θ, in column order
    active::Vector{Int}                  # other positions in (u0, p) with outer partials
    stores::Vector{_NSStore}
    y::Any                               # FOCEI: shifts of the reads; Laplace: partials before those of the reads
    C::Int
end
_NSCtx() = _NSCtx(:off, true, false, nothing, Int[], Int[], _NSStore[], nothing, 0)

# Settings that the route covers. The augmented state has another length than that of the model, so
# vector tolerances, callbacks and other options of the user would not fit.
# shortcut: Tsit5 only, and for Laplace at most 3 random effects per batch (more were not timed); widen
# after timing other explicit solvers and larger batches.
function _ns_applies(cache::_LLCache, nb::Int, exact::Bool)
    any(_ns_hasnet, values(cache.model_funs)) || return false
    cfg, alg = cache.solver_cfg, cache.alg
    kw = merge(cfg.kwargs, cache.ode_kwargs)
    scalar(k) = k === :verbose || (kw[k] isa Real && k in (:abstol, :reltol, :maxiters, :dt, :dtmin, :dtmax))
    return 0 < nb <= (exact ? 3 : 12) && cache.dual_compress && cache.twin === nothing && !_is_foce(cache) &&
        (alg isa Tsit5 || (alg isa _DefaultODEAlg && !alg.stiff && alg.probe === nothing)) &&
        cfg.fallback_alg === nothing && isempty(cache.ode_args) && all(scalar, keys(kw))
end

# `_onepass_logdet_derivatives` with the augmented solve. `nothing`: not covered, a failed solve or
# derivatives that are not finite; the caller then takes the usual route.
function _ns_onepass(hmode, dm::DataModel, info::REBatchInfo, θ, b, const_cache, cache::_LLCache, split)
    ctx = get!(_NSCtx, cache.focei_memo, :netsens_ctx)::_NSCtx
    ctx.slots === missing && return nothing
    nb = length(b)
    # the dual types of the inner gradient and Hessian, whose likelihood code is compiled already
    T = typeof(_nl_tag(_TagLogfB(), b, θ))
    D1 = ForwardDiff.Dual{T, Float64, nb}
    D0 = hmode isa _ExactHess ? ForwardDiff.Dual{T, D1, nb} : D1
    ctx.C = _nc(D0)
    d = try
        _fd(_ns_capture!, ctx, dm, info, θ, b, const_cache, cache, D0, Val(nb))::Bool || return nothing
        θw = copy(θ)
        θw[ctx.wθ] .= NaN     # a weight used outside of the ODE: no finite derivative
        hmode isa _ExactHess ? _ns_laplace(ctx, dm, info, θw, b, const_cache, cache, split, D0) :
            _ns_focei(ctx, hmode, dm, info, θw, b, const_cache, cache, split)
    finally
        ctx.mode = :off
    end
    if ctx.ok && d !== nothing && all(M -> all(isfinite, M), (d.grad_logf, d.Gθ, d.Jθ, d.Hex, d.Jb))
        ctx.worked = true
        return d
    end
    # never finite although the solves work: not a matter of this point
    ctx.worked || any(st -> st.sol === nothing, ctx.stores) || (ctx.slots = missing)
    return nothing
end

_ns_seed(::Type{ForwardDiff.Dual{T, Float64, n}}, x, i, ::Val{n}) where {T, n} =
    ForwardDiff.Dual{T}(x, ForwardDiff.Partials(ntuple(k -> Float64(k == i), Val(n))))
_ns_seed(::Type{ForwardDiff.Dual{T, V, n}}, x, i, v::Val{n}) where {T, V <: ForwardDiff.Dual, n} =
    ForwardDiff.Dual{T}(_ns_seed(V, x, i, v), ForwardDiff.Partials(ntuple(k -> convert(V, Float64(k == i)), Val(n))))

# Symbols outside of the differential equation. Weights used there need the usual route: most uses give a derivative that
# is NaN (see `_ns_onepass`), but a comparison with NaN is just `false`.
function _ns_other_syms(model)
    syms = Set{Symbol}(get_formulas(model).ir.var_syms)
    foreach(s -> union!(syms, s), values(get_re_syms(get_random(model))))
    model.de.prede === nothing || union!(syms, model.de.prede.meta.syms)
    model.de.initial === nothing || union!(syms, model.de.initial.ir.var_syms)
    # signals read by the formulas, with the earlier signals that they call
    union!(syms, model.formulas.required_signals)
    for line in Iterators.reverse(get_de_lines(get_de(model)))
        line.head === :(=) && line.args[1].args[1] in syms && _ns_add_syms!(syms, line.args[2])
    end
    return syms
end
_ns_add_syms!(syms, ex) = nothing
_ns_add_syms!(syms, ex::Symbol) = (push!(syms, ex); nothing)
_ns_add_syms!(syms, ex::Expr) = foreach(a -> _ns_add_syms!(syms, a), ex.args)

# Augmented solves of the batch at (θ, b) and the list of the state reads.
function _ns_capture!(ctx, dm, info, θ, b, const_cache, cache, ::Type{D0}, vn) where {D0}
    foreach(st -> st.sol = nothing, ctx.stores)     # the solutions of the last batch
    empty!(ctx.stores)
    ctx.ok, ctx.mode = true, :capture
    bD = D0[_ns_seed(D0, Float64(b[i]), i, vn) for i in eachindex(b)]
    lf = _laplace_logf_batch(dm, info, θ, bD, const_cache, cache)
    isfinite(lf) || return false
    if isempty(ctx.stores)      # no solver call: closed form or crossing events
        ctx.slots = missing
        return false
    end
    if isempty(ctx.wθ)
        # the weights in the right-hand side must be a fixed effect as it is
        st, slots = first(ctx.stores), ctx.slots
        if all(n -> n isa Symbol && hasproperty(θ, n), slots.names) && isdisjoint(slots.names, _ns_other_syms(get_model(dm)))
            ctx.wθ = reduce(vcat, [_flat_positions(θ, (n,)) for n in slots.names])
        end
        if θ[ctx.wθ] != [_laplace_value(st.vals[st.nu + j]) for j in slots.weights]
            ctx.slots = missing
            return false
        end
    end
    r = 0
    for st in ctx.stores
        st.r0 = r
        r += length(st.reads)
    end
    return ctx.ok
end

# FOCEI: the one-pass derivatives with the D0 components y of the state reads in place of the weights,
# then the columns of the weights = (columns of y) S.
struct _NSYCtx
    ctx::_NSCtx
end
(c::_NSYCtx)(θv, yv) = (c.ctx.y = yv; c.ctx.mode = :read; nothing)
function _ns_focei(ctx, hmode, dm, info, θ, b, const_cache, cache, split)
    w, nθ = ctx.wθ, length(θ)
    ny = ctx.C * sum(st -> length(st.reads), ctx.stores)
    ny += mod(-(length(setdiff(split[1], w)) + ny + length(b)), _NS_CHUNK)
    d = _onepass_logdet_derivatives(
        hmode, dm, info, θ, b, const_cache, cache, nothing;
        split = split, ysplit = (; w, y = zeros(ny), ctx = _NSYCtx(ctx))
    )
    (d === nothing || d.grad_logf === nothing) && return nothing
    S = zeros(ny, length(w))
    foreach(st -> _ns_sens!(S, st, st.sol, ctx.C), ctx.stores)
    function columns(M)
        A = M[:, 1:nθ]
        A[:, w] = view(M, :, (nθ + 1):(nθ + ny)) * S
        return A
    end
    return _OnePassDerivs(columns(d.Gθ), columns(d.Jθ), d.Hex, d.Jb, vec(columns(permutedims(d.grad_logf))), d.g)
end
function _ns_sens!(S, st, sol, C)
    for (r, (i, t)) in enumerate(st.reads)
        U = _ns_state(sol, t)
        L = length(U) ÷ C
        o = st.nu + (i - 1) * (L ÷ st.nu - 1)
        for c in 1:C
            S[(st.r0 + r - 1) * C + c, :] = view(U, ((c - 1) * L + o) .+ axes(S, 2))
        end
    end
    return nothing
end
_ns_state(sol, t) = _de_state_at(sol, 1:length(first(sol.u)), t)

# Laplace: with one seed per state read u_r outside of the D0 arithmetic, ∂log f/∂u_r is a D0 number,
# and the components of sum_r (∂log f/∂u_r) S_r in D0 products are the weight derivatives of
# [log f; ∇_b log f; ∇²_b log f].
function _ns_laplace(ctx, dm, info, θ, b, const_cache, cache, split, ::Type{D0}) where {D0}
    Jx = o -> _fd(_ns_J_laplace, ctx, dm, info, θ, b, const_cache, cache, o, D0, Val(length(b)))::Matrix{Float64}
    return _onepass_from_F(nothing, dm, info, θ, b, const_cache, cache, nothing; with_logf = true, split = split, Jx = Jx)
end
function _ns_J_laplace(ctx, dm, info, θ, b, const_cache, cache, o, ::Type{D0}, vn::Val{nb}) where {D0, nb}
    N, C = _NS_CHUNK, _nc(D0)
    Y = ForwardDiff.Dual{_TagNSX, D0, N}
    ox = setdiff(o, ctx.wθ)
    nx = length(ox)
    n = nx + nb + sum(st -> length(st.reads), ctx.stores)
    seed(v, i) = ForwardDiff.Dual{_TagNSX}(v, _ns_unit(D0, i, Val(N)))
    X = Matrix{Float64}(undef, C, n)
    for lo in 0:N:(n - 1)
        θv = _theta_with(θ, ox, Y[seed(convert(D0, θ[ox[q]]), q - lo) for q in 1:nx])
        bv = Y[seed(_ns_seed(D0, Float64(b[i]), i, vn), nx + i - lo) for i in 1:nb]
        ctx.y, ctx.mode = nx + nb - lo, :read
        l = _laplace_logf_batch(dm, info, θv, bv, const_cache, cache)::Y
        for q in (lo + 1):min(n, lo + N)
            v = _cmp(ForwardDiff.partials(l, q - lo)::D0)
            for c in 1:C      # a failed evaluation has zero partials
                X[c, q] = isfinite(l) ? v[c] : NaN
            end
        end
    end
    M = zeros(length(ctx.wθ), C)      # weights x components
    tri = _prod_table(D0)
    for st in ctx.stores
        _ns_chain!(M, st, st.sol, view(X, :, (nx + nb + st.r0) .+ (1:length(st.reads))), tri, C)
    end
    # rows [log f; ∇_b log f; vech ∇²_b log f] as components
    comp(l1, l2) = l1 * (1 + nb) + l2 + 1
    rows = vcat(comp(0, 0), [comp(0, k) for k in 1:nb], [comp(a, c) for c in 1:nb for a in 1:c])
    J = Matrix{Float64}(undef, length(rows), length(o) + nb)
    J[:, Vector{Int}(indexin(ctx.wθ, o))] = permutedims(M[:, rows])
    J[:, Vector{Int}(indexin(ox, o))] = X[rows, 1:nx]
    J[:, (length(o) + 1):end] = X[rows, (nx + 1):(nx + nb)]
    return J
end
# M[weight, c] += component c of sum_r ρ_r S_r
function _ns_chain!(M, st, sol, ρ, tri, C)
    for (r, (i, t)) in enumerate(st.reads)
        U = _ns_state(sol, t)
        L = length(U) ÷ C
        o = st.nu + (i - 1) * (L ÷ st.nu - 1)
        for (a, b, c) in tri
            f = ρ[a, r]
            f == 0 && continue
            @inbounds @simd ivdep for j in axes(M, 1)
                M[j, c] += f * U[(b - 1) * L + o + j]
            end
        end
    end
    return nothing
end

# Called by `_ll_solve_de` in place of the solve while the route is on: the solution that the formulas
# read, or `nothing` (the evaluation counts as failed).
function _ns_hook(ctx::_NSCtx, cache, idx::Int, @nospecialize(prob), layout, u0::Vector{Y}, p::Vector{Y}, events) where {Y}
    key = (:netsens, idx)
    if ctx.mode === :read
        st = ctx.slots === missing ? nothing : get(cache.focei_memo, key, nothing)
        w = st === nothing ? nothing : _ns_reader(cache, ctx, st::_NSStore, u0, p)
        w === nothing && (ctx.ok = false)
        return w
    end
    f, rates = _ns_base(prob.f.f)
    if ctx.slots === nothing
        ctx.slots = _ns_find_slots(f, Float64[_laplace_value(x) for x in u0], Float64[_laplace_value(x) for x in p], prob.tspan[1])
    end
    # not covered: too few or modified weights, weights with random effects
    if ctx.slots === missing || !_layout_dual_free(layout) || length(p) != length(ctx.slots.isw) ||
            any(j -> !all(iszero, Base.tail(_cmp(p[j]))), ctx.slots.weights)
        ctx.slots = missing
        return nothing
    end
    # a reset event sets the value of a state but not the entries of S; a steady state depends on the weights
    events === nothing || (isempty(get_reset_by_time(events)) && !_has_ss(events)) || return nothing
    st = get!(cache.focei_memo, key) do
        _NSStore(nothing, nothing, 0, nothing, 0, Tuple{Int, Float64}[], Dict{Tuple{Int, Float64}, Int}(), 0)
    end::_NSStore
    st.args = (; prob, f, rates, init = rates === nothing || isempty(rates) ? nothing : copy(get_init_infusion_rates(events)), tri = _prod_table(Y))
    st.vals, st.nu, st.nact = vcat(u0, p), length(u0), -1
    # what depends on b carries outer partials in any case: known now, it saves a second compiled solve
    _ns_activate!(j -> !all(iszero, Base.tail(_cmp(st.vals[j]))), cache, ctx, st) || return nothing
    push!(ctx.stores, st)
    return _NSCap{Y}(ctx, st)
end
_ns_base(g::DERHSFlat) = (g, nothing)
_ns_base(g) = (g.f!, g.infusion_rates)      # the closure of `_with_infusion`

# Networks that the right-hand side calls at (u0, p, t0): positions of their weights in p, names of
# these parameters, network of every output in the order of the calls. `missing`: not covered.
function _ns_find_slots(f, u0, p, t0)
    hasproperty(f.funs, :__de_switch__) && return missing     # its callback reads and moves the plain state
    lg = NTuple{3, Int}[]
    funs = map(g -> _ns_replace(net -> _NetProbe(net, lg), g), f.funs)
    DERHSFlat(f.inner!, f.layout, funs, f.states)(zero(u0), u0, p, t0)
    (isempty(lg) || any(l -> l[1] == 0, lg)) && return missing
    nets = unique(l[1:2] for l in lg)
    rng = [a:(a + n - 1) for (a, n) in nets]
    weights = reduce(vcat, rng)
    (length(weights) >= _NS_MIN_WEIGHTS && allunique(weights)) || return missing
    isw = falses(length(p))
    isw[weights] .= true
    names = [findfirst(s -> !(s isa DEVarConst) && s.offset == first(r), f.layout) for r in rng]
    return (; rng, weights, isw, names, outs = [findfirst(==(l[1:2]), nets) for l in lg for _ in 1:l[3]])
end

# one type for the right-hand sides of all models, so the solver is compiled once
struct _NSErased
    f::Any
end
(g::_NSErased)(dU, U, p, t) = (g.f(dU, U, p, t); nothing)

function _ns_solve!(cache, ctx, st)
    slots, rates = ctx.slots, st.args.rates
    K = st.nu + length(slots.outs) + count(>(st.nu), ctx.active)
    sol = _fd(_ns_solve_aug, cache, st.args, slots, st.vals, st.nu, ctx.active, Val(K))
    # not covered: without this every gradient would repeat the solve in vain
    sol === missing && (ctx.slots = missing)
    st.sol = coalesce(sol, nothing)
    st.args.init === nothing || copyto!(rates, st.args.init)
    st.nact = length(ctx.active)
    return st.sol !== nothing
end
function _ns_solve_aug(cache, args, slots, vals::Vector{D0}, nu, active, ::Val{K}) where {D0, K}
    prob, f = args.prob, args.f
    DD = ForwardDiff.Dual{_TagNS, D0, K}
    nw, ny = length(slots.weights), length(slots.outs)
    ncol = nw + length(active)
    C = _nc(D0)
    L = nu * (1 + ncol)
    np = length(vals) - nu
    cols = cumsum(vcat(0, length.(slots.rng)))
    buf = _NSBuf(
        Ref(0), Ref(true), [zeros(length(slots.rng[k]), C) for k in slots.outs], zeros(Int, ny),
        Dict(first(r) => cols[k] for (k, r) in enumerate(slots.rng))
    )
    w = fill(NaN, np)
    w[slots.weights] .= (_laplace_value(vals[nu + j]) for j in slots.weights)
    funs = map(g -> _ns_replace(net -> _NetTape{D0, K}(net, buf, nu, w), g), f.funs)
    pd = DD[convert(DD, vals[nu + j]) for j in 1:np]
    pd[slots.weights] .= convert(DD, D0(NaN))      # a weight used outside of its network fails the solve
    qcol = Int[]
    U0 = zeros(L * C)
    for (a, j) in enumerate(active)
        if j > nu
            push!(qcol, nw + a)
            pd[j - nu] = ForwardDiff.Dual{_TagNS}(vals[j], _ns_unit(D0, nu + ny + length(qcol), Val(K)))
        else
            U0[nu + (j - 1) * ncol + nw + a] = 1.0
        end
    end
    for i in 1:nu
        U0[i:L:end] .= _cmp(vals[i])
    end
    g = DERHSFlat(f.inner!, f.layout, funs, f.states)
    rhs = _NSRHS{typeof(g), D0, K}(g, pd, Vector{DD}(undef, nu), Vector{DD}(undef, nu), buf, ncol, qcol, args.tri)
    pr = ODEProblem{true, SciMLBase.FullSpecialize}(
        _NSErased(_with_infusion(rhs, args.rates)), U0, prob.tspan, SciMLBase.NullParameters(); prob.kwargs...
    )
    kw = _ode_solve_kwargs(cache.solver_cfg.kwargs, cache.ode_kwargs, NamedTuple())
    budget = get(kw, :maxiters, get(prob.kwargs, :maxiters, 5000))
    default = cache.alg isa _DefaultODEAlg      # then with the budget of the first attempt in `_ode_solve`
    sol = solve(pr, default ? Tsit5() : cache.alg; kw..., maxiters = default ? budget ÷ 5 : budget)
    buf.known[] || return missing      # a network call that the start does not show
    return SciMLBase.successful_retcode(sol) ? sol : nothing
end

# Solutions for the formulas, read from the augmented one.
struct _NSCap{D0}                                # at (θ, b), records the reads
    ctx::_NSCtx
    st::_NSStore
end
struct _NSRead{Y, DX, C}                         # FOCEI
    ctx::_NSCtx
    st::_NSStore
    acts::Vector{Tuple{Int, NTuple{C, DX}}}      # (column of S, scalar with its outer partials)
    tri::Vector{NTuple{3, Int}}
end
struct _NSReadX{Y, D0}                           # Laplace
    ctx::_NSCtx
    st::_NSStore
    acts::Vector{Tuple{Int, Int, D0}}            # (column of S, outer partial, coefficient)
    pos0::Int                                    # outer partial of read r: pos0 + r
end
const _NSAny = Union{_NSCap, _NSRead, _NSReadX}
_ytype(::_NSCap{D0}) where {D0} = D0
_ytype(::_NSRead{Y}) where {Y} = Y
_ytype(::_NSReadX{Y}) where {Y} = Y
function _de_state_at(w::_NSAny, i, t)
    t isa ForwardDiff.Dual && (w.ctx.ok = false)      # not covered (`dual_compress` excludes it already)
    return _ns_read(w, w.st.sol, i, Float64(_laplace_value(t)))::_ytype(w)
end
_de_state_at(w::_NSAny, idx::AbstractUnitRange, t) = _ytype(w)[_de_state_at(w, i, t) for i in idx]
_de_start_time(w::_NSAny) = _de_start_time(w.st.sol)
_de_end_time(w::_NSAny) = _de_end_time(w.st.sol)

function _ns_read(w::_NSCap{D0}, sol, i, t) where {D0}
    U = _ns_state(sol, t)
    get!(w.st.ridx, (i, t)) do
        push!(w.st.reads, (i, t))
        length(w.st.reads)
    end
    return _ns_at(D0, U, length(U) ÷ _nc(D0), i)
end
function _ns_read(w::_NSRead{Y, DX, C}, sol, i, t) where {Y, Tx, N, DX <: ForwardDiff.Dual{Tx, Float64, N}, C}
    st, ctx = w.st, w.ctx
    U = _ns_state(sol, t)
    L = length(U) ÷ ctx.C
    o = st.nu + (i - 1) * (L ÷ st.nu - 1)
    acc = zeros(ForwardDiff.Partials{N, Float64}, C)
    @inbounds for (col, P) in w.acts, (a, b, c) in w.tri
        acc[c] += U[(a - 1) * L + o + col] * ForwardDiff.partials(P[b])
    end
    r = get(st.ridx, (i, t), 0)
    r == 0 && (ctx.ok = false)
    y = ctx.y::Vector{DX}
    return reinterpret(
        Y, ntuple(Val(C)) do c
            q = r == 0 ? acc[c] : acc[c] + ForwardDiff.partials(y[(st.r0 + r - 1) * ctx.C + c])
            DX(U[(c - 1) * L + i], q)
        end
    )
end
function _ns_read(w::_NSReadX{Y, D0}, sol, i, t) where {D0, N, Y <: ForwardDiff.Dual{_TagNSX, D0, N}}
    st = w.st
    U = _ns_state(sol, t)
    L = length(U) ÷ _nc(D0)
    o = st.nu + (i - 1) * (L ÷ st.nu - 1)
    d = zeros(D0, N)
    for (col, n, a) in w.acts
        d[n] += _ns_at(D0, U, L, o + col) * a
    end
    r = get(st.ridx, (i, t), 0)
    r == 0 && (w.ctx.ok = false)
    n = w.pos0 + r
    r > 0 && 1 <= n <= N && (d[n] += one(D0))
    return ForwardDiff.Dual{_TagNSX}(_ns_at(D0, U, L, i), ForwardDiff.Partials(ntuple(n -> @inbounds(d[n]), Val(N))))
end

_innermost(::Type{ForwardDiff.Dual{T, V, N}}) where {T, V, N} = V === Float64 ? ForwardDiff.Dual{T, V, N} : _innermost(V)
_innermost(::Type) = Nothing

function _ns_reader(cache, ctx, st, u0::Vector{Y}, p::Vector{Y}) where {Y}
    Y <: ForwardDiff.Dual{_TagNSX} && return _ns_reader_laplace(cache, ctx, st, vcat(u0, p))
    DX = _innermost(Y)
    DX <: ForwardDiff.Dual{<:ForwardDiff.Tag{_TagOnePassX}} || return nothing
    C = sizeof(Y) ÷ sizeof(DX)
    (C == 1 || C == ctx.C) || return nothing
    return _ns_reader_focei(cache, ctx, st, vcat(u0, p), DX, Val(C))
end
function _ns_reader_focei(cache, ctx, st, vals, ::Type{DX}, ::Val{C}) where {DX, C}
    comps(j) = reinterpret(NTuple{C, DX}, vals[j])
    _ns_activate!(j -> any(x -> !iszero(ForwardDiff.partials(x)), comps(j)), cache, ctx, st) || return nothing
    acts = Tuple{Int, NTuple{C, DX}}[(length(ctx.wθ) + a, comps(j)) for (a, j) in enumerate(ctx.active)]
    return _NSRead{eltype(vals), DX, C}(ctx, st, acts, C == 1 ? _prod_table(Float64) : st.args.tri)
end
function _ns_reader_laplace(cache, ctx, st, vals::Vector{Y}) where {D0, N, Y <: ForwardDiff.Dual{_TagNSX, D0, N}}
    nz(a) = !all(iszero, _cmp(a))
    _ns_activate!(j -> any(nz, ForwardDiff.partials(vals[j]).values), cache, ctx, st) || return nothing
    acts = Tuple{Int, Int, D0}[
        (length(ctx.wθ) + a, n, ForwardDiff.partials(vals[j], n))
            for (a, j) in enumerate(ctx.active) for n in 1:N if nz(ForwardDiff.partials(vals[j], n))
    ]
    return _NSReadX{Y, D0}(ctx, st, acts, ctx.y::Int + st.r0)
end
# Every scalar of (u0, p) besides the weights that carries outer partials gets a column of S.
function _ns_activate!(carries, cache, ctx, st)
    for j in eachindex(st.vals)
        ((j > st.nu && ctx.slots.isw[j - st.nu]) || j in ctx.active) && continue
        carries(j) && push!(ctx.active, j)
    end
    # many further parameters, for example a network of another package: forward mode for all
    if count(>(st.nu), ctx.active) > 12
        ctx.slots = missing
        return false
    end
    return st.nact == length(ctx.active) || _ns_solve!(cache, ctx, st)
end

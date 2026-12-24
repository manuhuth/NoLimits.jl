using MCMCChains
using Random
using Statistics

# MCMC samples the natural scale, so a draw can leave a scale's domain (#422).
_in_scale_domain(k, x) = k === :log ? x > 0 :
    _is_logit_scale(k) ? _logit_domain(k)[1] <= x <= _logit_domain(k)[2] : true

function _chain_keys_for_free(fe::FixedEffects, free_names::Vector{Symbol})
    spec_map = _spec_map(fe)
    θ0_u = get_θ0_untransformed(fe)
    out = String[]
    for name in free_names
        v = getproperty(θ0_u, name)
        spec = spec_map[name]
        if v isa Number
            push!(out, string(name))
        elseif spec.kind == :lie && spec.lie !== nothing
            # Structured Lie: one key per free (λ/α) slot, matching the transformed count.
            for k in eachindex(spec.lie.free_idx)
                push!(out, string(name, "[", k, "]"))
            end
        elseif spec.kind == :cholesky && v isa AbstractMatrix
            n = size(v, 1)
            # Column-major lower triangle, the `_vech_lower` order of the flat names.
            for j in 1:n
                for i in j:n
                    push!(out, string(name, "[", i, ",", j, "]"))
                end
            end
        elseif (spec.kind == :expm || spec.kind == :lie) && v isa AbstractMatrix
            n = size(v, 1)
            # Column-major upper triangle, the natural-coordinate order of `_coords_for_param`.
            for j in 1:n
                for i in 1:j
                    push!(out, string(name, "[", i, ",", j, "]"))
                end
            end
        elseif spec.kind == :stickbreak && v isa AbstractVector
            # Drop last (determined) probability; first k-1 natural components.
            for i in 1:(length(v) - 1)
                push!(out, string(name, "[", i, "]"))
            end
        elseif spec.kind == :stickbreakrows && v isa AbstractMatrix
            # Drop last column of each row; n*(n-1) components in row-major order.
            n = size(v, 1)
            for i in 1:n
                for j in 1:(n - 1)
                    push!(out, string(name, "[", i, ",", j, "]"))
                end
            end
        elseif spec.kind == :lograterows && v isa AbstractMatrix
            # Off-diagonal entries in row-major order.
            n = size(v, 1)
            for i in 1:n
                for j in 1:n
                    i == j && continue
                    push!(out, string(name, "[", i, ",", j, "]"))
                end
            end
        else
            for idx in CartesianIndices(v)
                idx_txt = join(Tuple(idx), ",")
                push!(out, string(name, "[", idx_txt, "]"))
            end
        end
    end
    return out
end

# Accepted spellings of one coordinate key. MCMCChains prints matrix indices as
# "Ω[1, 1]" while the package's flat-name convention writes "Ω[1,1]"; the single
# naming authority is this variant list, used by every chain/posterior lookup.
# Per chain key of `_chain_keys_for_free`: `:eigen` / `:angle` for the free eigenvalue
# and rotation slots of a structured RealLiePSDMatrix, which is sampled on these free
# coordinates (#532); `:none` for every other coordinate.
function _structured_lie_slots(fe::FixedEffects, free_names::Vector{Symbol})
    spec_map = _spec_map(fe)
    out = Symbol[]
    for name in free_names
        spec = spec_map[name]
        if spec.kind === :lie && spec.lie !== nothing
            for idx in spec.lie.free_idx
                push!(out, idx <= spec.lie.n ? :eigen : :angle)
            end
        else
            append!(out, fill(:none, length(_chain_keys_for_free(fe, [name]))))
        end
    end
    return out
end

# Map the sampled free coordinates of structured Lie slots to their natural coordinates
# (eigenvalue = `_lie_eig_inverse` of the slot; rotation coefficients unchanged), in place. Returns
# the draws before the map, which are the transformed-scale values of these slots.
function _structured_lie_natural!(draws::AbstractMatrix, slots::AbstractVector{Symbol})
    raw = copy(draws)
    for j in eachindex(slots)
        slots[j] === :eigen && (@views draws[:, j] .= _lie_eig_inverse.(draws[:, j]))
    end
    return raw
end

@inline function _chain_key_variants(key::AbstractString)
    return (String(key), replace(key, "," => ", "), replace(key, " " => ""))
end

@inline function _lookup_chain_index(idx_map::Dict{String, Int}, key::String)
    for k in _chain_key_variants(key)
        haskey(idx_map, k) && return idx_map[k]
    end
    return 0
end

function _compute_uq_chain(
        res::FitResult;
        level::Float64,
        constants::Union{Nothing, NamedTuple},
        mcmc_warmup::Union{Nothing, Int},
        mcmc_draws::Union{Nothing, Int},
        default_draws::Int,
        rng::AbstractRNG,
        importance = nothing      # draws of `_bv_importance_sample`
    )
    method = get_method(res)
    # Chain UQ only needs the posterior chain, which the result carries - so route on the
    # result type (a custom Bayesian method packaged via build_fit_result is first-class here).
    (
        method isa MCMC || method isa VI || _is_bayesvem_fit(res) ||
            get_result(res) isa MCMCResult || get_result(res) isa VIResult
    ) ||
        error("Chain UQ requires a posterior-chain fit result (MCMC/VI/BayesVEM or an MCMCResult).")

    dm = get_data_model(res)
    dm === nothing &&
        error("This fit result does not store a DataModel; pass store_data_model=true when fitting, or pass the DataModel to compute_uq via its `dm` keyword.")

    constants_use = _resolve_fit_kw(res, constants, :constants, NamedTuple())
    fe = get_fixed(get_model(dm))
    free_names = _free_fixed_names(fe, constants_use)
    isempty(free_names) &&
        error("No free fixed effects are available for UQ after applying constants.")

    active_mask = _active_mask_for_free(fe, free_names)
    active_idx = findall(identity, active_mask)
    isempty(active_idx) &&
        error("No UQ-eligible fixed-effect coordinates found. Mark parameters with calculate_se=true and ensure they are not fixed via constants.")
    free_flat_names = _flat_names_for_free(fe, free_names)
    active_names = free_flat_names[active_idx]
    chain_keys = _chain_keys_for_free(fe, free_names)
    length(chain_keys) == length(active_mask) ||
        error("Internal UQ error: chain-key layout does not match fixed-effect layout.")
    active_keys = chain_keys[active_idx]
    lie_slot = _structured_lie_slots(fe, free_names)[active_idx]

    draws_n = Matrix{Float64}(undef, 0, 0)
    diag = NamedTuple()
    if method isa MCMC || get_result(res) isa MCMCResult
        chain = get_chain(res)
        names = _chain_param_names(chain)
        idx_map = Dict{String, Int}()
        for (i, n) in enumerate(names)
            idx_map[string(n)] = i
        end

        arr = _chain_array3(chain)
        n_iter, _, n_chains = size(arr)

        warmup = mcmc_warmup === nothing ? _uq_mcmc_warmup(res) : Int(mcmc_warmup)
        # Clamping stays (callers rely on it), but it is no longer silent: it used to
        # leave a single retained sample with no sign the request was not honoured (#211).
        warmup > n_iter - 1 &&
            @warn "Requested warmup $(warmup) is not below the chain length $(n_iter); clamping to $(max(0, n_iter - 1)), which leaves only $(n_iter - max(0, n_iter - 1)) draw(s) per chain for UQ."
        warmup = clamp(warmup, 0, max(0, n_iter - 1))
        first_keep = warmup + 1
        first_keep <= n_iter || error("No post-warmup MCMC samples are available for UQ.")

        draw_pairs = Tuple{Int, Int}[]
        sizehint!(draw_pairs, (n_iter - warmup) * n_chains)
        for c in 1:n_chains
            for it in first_keep:n_iter
                push!(draw_pairs, (it, c))
            end
        end
        isempty(draw_pairs) && error("No MCMC samples available after warmup.")
        available_draws = length(draw_pairs)

        if mcmc_draws !== nothing
            mcmc_draws > 0 || error("mcmc_draws must be positive.")
            if mcmc_draws < length(draw_pairs)
                perm = randperm(rng, length(draw_pairs))
                draw_pairs = draw_pairs[perm[1:mcmc_draws]]
            elseif mcmc_draws > length(draw_pairs)
                @warn "mcmc_draws=$(mcmc_draws) exceeds the $(length(draw_pairs)) post-warmup draws available; using all of them."
            end
        end
        used_draws = length(draw_pairs)
        requested_draws = mcmc_draws === nothing ? available_draws : Int(mcmc_draws)
        @info "MCMC UQ draws" requested = requested_draws available = available_draws used = used_draws warmup = warmup n_iter = n_iter n_chains = n_chains

        draws_n = Matrix{Float64}(undef, length(draw_pairs), length(active_keys))
        for (i, (it, ch)) in enumerate(draw_pairs)
            for (j, key) in enumerate(active_keys)
                idx = _lookup_chain_index(idx_map, key)
                idx == 0 &&
                    error("MCMC chain is missing fixed-effect coordinate $(key). Available chain names include $(collect(keys(idx_map))[1:min(end, 10)]).")
                draws_n[i, j] = Float64(arr[it, idx, ch])
            end
        end
        draws_z = _structured_lie_natural!(draws_n, lie_slot)
        diag = (;
            chain_scale = :natural,
            warmup = warmup,
            n_samples = size(draws_n, 1),
            requested_draws = requested_draws,
            available_draws = available_draws,
            used_draws = used_draws,
            n_iter = n_iter,
            n_chains = n_chains,
            n_active_parameters = length(active_idx),
            source = :mcmc_chain,
        )
    else
        requested_draws = mcmc_draws === nothing ? Int(default_draws) : Int(mcmc_draws)
        requested_draws > 0 || error("mcmc_draws must be positive.")
        vi_draws = importance === nothing ?
            sample_posterior(res; n_draws = requested_draws, rng = rng, return_names = true) : importance
        raw_draws = vi_draws.draws
        coord_names = vi_draws.names
        size(raw_draws, 1) >= 1 || error("VI posterior sampling returned no draws.")

        idx_map = Dict{String, Int}()
        for (i, n) in enumerate(coord_names)
            idx_map[string(n)] = i
        end

        draws_n = Matrix{Float64}(undef, size(raw_draws, 1), length(active_keys))
        for (j, key) in enumerate(active_keys)
            idx = _lookup_chain_index(idx_map, key)
            idx == 0 &&
                error("VI posterior is missing fixed-effect coordinate $(key). Available coordinates include $(collect(keys(idx_map))[1:min(end, 10)]).")
            draws_n[:, j] .= Float64.(raw_draws[:, idx])
        end
        draws_z = _structured_lie_natural!(draws_n, lie_slot)

        n_draws_used = size(draws_n, 1)
        importance === nothing && @info "VI UQ draws" requested = requested_draws used = n_draws_used n_active_parameters = length(active_idx)
        diag = (;
            chain_scale = :natural,
            warmup = 0,
            n_samples = n_draws_used,
            requested_draws = requested_draws,
            available_draws = n_draws_used,
            used_draws = n_draws_used,
            n_iter = missing,
            n_chains = 1,
            n_active_parameters = length(active_idx),
            source = importance !== nothing ? :bayesvem_importance : _is_bayesvem_fit(res) ? :bayesvem_posterior : :vi_posterior,
        )
        importance === nothing || (diag = merge(diag, importance.info))
    end

    est_n = vec(mean(draws_n; dims = 1))
    intervals_n = _intervals_from_draws(draws_n, level)
    Vn = _cov_from_draws(draws_n)

    # The chain is stored on the natural scale, so the transformed-scale summaries have to
    # be built by pushing every draw forward (#306). Only the monotone scalar kinds have a
    # per-coordinate forward map; a structured block (cholesky/expm/lie/stickbreak/
    # lograterows) is reconstructed from its whole natural value, which the chain draws do
    # not carry per coordinate, so those coordinates stay on the natural scale and are
    # listed in the diagnostics.
    active_kinds = _flat_transform_kinds_for_free(fe, free_names)[active_idx]
    draws_t = copy(draws_n)
    natural_only = Symbol[]
    out_of_domain = Symbol[]
    for j in eachindex(active_kinds)
        k = active_kinds[j]
        if lie_slot[j] != :none
            # structured Lie: the sampled free coordinates are the transformed scale
            @views draws_t[:, j] .= draws_z[:, j]
        elseif !_is_monotone_scalar_kind(k)
            push!(natural_only, active_names[j])
        elseif all(x -> _in_scale_domain(k, x), @view(draws_n[:, j]))
            @views draws_t[:, j] .= _scalar_forward.(k, draws_n[:, j])
        else
            # MCMC samples the natural scale, so draws can leave the domain (#422)
            push!(out_of_domain, active_names[j])
        end
    end
    isempty(out_of_domain) ||
        @warn "Chain UQ: some draws of these coordinates lie outside the domain of their scale; they are reported on the natural scale for scale = :transformed." parameters = unique(
        out_of_domain
    ) maxlog = 1
    isempty(natural_only) ||
        @warn "Chain UQ: these coordinates have no per-coordinate forward transform and are reported on the natural scale for scale = :transformed." parameters = unique(
        natural_only
    ) maxlog = 1
    append!(natural_only, out_of_domain)
    diag = merge(
        diag, (; transformed_scale_natural_only = natural_only, coordinate_transforms = active_kinds)
    )

    est_t = vec(mean(draws_t; dims = 1))
    intervals_t = _intervals_from_draws(draws_t, level)
    Vt = _cov_from_draws(draws_t)

    return UQResult(
        importance === nothing ? :chain : :importance,
        _method_symbol(method),
        active_names,
        nothing,
        est_t,
        est_n,
        intervals_t,
        intervals_n,
        Vt,
        Vn,
        draws_t,
        copy(draws_n),
        diag
    )
end

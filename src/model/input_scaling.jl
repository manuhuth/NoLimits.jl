export scale_inputs

# A network or soft tree whose inputs are centred and divided by fixed numbers first. It stands
# in the place of the function in `get_model_funs`.
struct _ScaledInputs{F, T}
    f::F
    center::Vector{T}
    scale::Vector{T}
end
_scaled_input(g::_ScaledInputs, x) = (x .- g.center) ./ g.scale
(g::_ScaledInputs)(x, θ) = g.f(_scaled_input(g, x), θ)
_model_fun_stacked(g::_ScaledInputs, xs, w) = _model_fun_stacked(g.f, map(x -> _scaled_input(g, x), xs), w)
_dense_layers(g::_ScaledInputs) = _dense_layers(g.f)
_dense_vjp(g::_ScaledInputs, X, w, Ȳ) = _dense_vjp(g.f, _scaled_input(g, X), w, Ȳ)

struct _InputRecorder{F}
    f::F
    xs::Vector{Vector{Float64}}
    other::Base.RefValue{Bool}     # something else came in
end
_InputRecorder(f) = _InputRecorder(f, Vector{Float64}[], Ref(false))
function (r::_InputRecorder)(x, θ)
    # the Jacobian of an implicit solver: the same inputs as in its other calls
    eltype(x) <: ForwardDiff.Dual && return r.f(x, θ)
    if x isa AbstractVector{<:Real} && (isempty(r.xs) ? _takes_floats(r.f, x, θ) : length(x) == length(first(r.xs)))
        push!(r.xs, collect(Float64, x))
    else
        r.other[] = true
    end
    return r.f(x, θ)
end
# Whole numbers can be the tokens of an embedding layer, which refuses other numbers.
_takes_floats(f, x::AbstractVector{<:AbstractFloat}, θ) = true
function _takes_floats(f, x, θ)
    return try
        f(collect(Float64, x), θ)
        true
    catch err
        err isa InterruptException && rethrow()
        false
    end
end

"""
    scale_inputs(dm::DataModel) -> DataModel

Centre and scale the inputs of every neural network and soft tree of the model: `NN(x, ζ)`
becomes `NN((x .- m) ./ s, ζ)` with the mean `m` of each input and twice its standard deviation `s`, so
that most values lie between -1 and 1. They are taken from one data set simulated at the starting
values, so states of a differential equation and random effects as inputs are covered too. An input
that does not vary is only centred. A network with other inputs than a vector of numbers (images,
tokens) stays as it is, with a warning.

The starting weights of a network suit inputs of size 1. With an age in years or a dose in mg the
hidden units start saturated, and many fits stop far from the best one. Weights read from a fit
belong to the scaled inputs.

`m` and `s` are constants of the model in the returned `DataModel`. Give that `DataModel` to
[`load_fit`](@ref), and build the `DataModel` of new data from its model, not from the original one:

```julia
dm = scale_inputs(DataModel(model, df; primary_id = :ID, time_col = :t))
res = fit_model(dm, FOCEI(); penalty = (; ζ = :auto))
dm_new = DataModel(get_model(dm), df_new; primary_id = :ID, time_col = :t)
```
"""
function scale_inputs(dm::DataModel)
    model = get_model(dm)
    funs = get_model_funs(model)
    blocks = [
        p for p in values(get_params(get_fixed(model)))
            if p isa Union{NNParameters, SoftTreeParameters} && !(funs[p.function_name] isa _ScaledInputs)
    ]
    isempty(blocks) &&
        throw(ArgumentError("scale_inputs: the model has no neural network or soft tree with unscaled inputs."))
    rec = NamedTuple(p.function_name => _InputRecorder(funs[p.function_name]) for p in blocks)
    rec_dm = _with_model_funs(dm, merge(funs, rec))
    for r in rec     # calls while the DataModel was built
        empty!(r.xs)
        r.other[] = false
    end
    simulate_data(rec_dm; rng = Random.Xoshiro(1))
    return _with_model_funs(dm, merge(funs, map(_scaled_from_record, rec, NamedTuple{keys(rec)}(keys(rec)))))
end

function _scaled_from_record(r::_InputRecorder, name::Symbol)
    xs = filter(x -> all(isfinite, x), r.xs)
    if r.other[] || isempty(xs)
        @warn "scale_inputs: the inputs of $(name) are not scaled. This needs finite vectors of numbers, all of one length, and not the tokens of an embedding layer."
        return r.f
    end
    X = reduce(hcat, xs)
    m = vec(mean(X; dims = 2))
    # 2 SD: with 1 the hidden units start steeper, and penalized fits ended worse on 5 of 8 test problems
    s = 2 .* vec(std(X; dims = 2, corrected = false))
    return _ScaledInputs(r.f, m, [si > 1.0e-8 * max(abs(mi), 1) ? si : 1.0 for (mi, si) in zip(m, s)])
end

# The same data with other model functions; everything derived from the model is built again.
function _with_model_funs(dm::DataModel, funs::NamedTuple)
    model = get_model(dm)
    fe = get_fixed(model)
    fixed = _with_fields(fe, (; extras = _with_fields(fe.extras, (; model_funs = funs))))
    model = _with_fields(model, (; fixed = _with_fields(model.fixed, (; fixed))))
    return _reconstruct_data_model(get_df(dm), _build_saved_config(dm), model)
end

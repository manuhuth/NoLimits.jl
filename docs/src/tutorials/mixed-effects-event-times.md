# Event Times and Joint Models

Some outcomes are the time until something happens: a relapse, a discharge, a machine failure. Such data are rarely complete. For some persons the study ends before the event. For others the event is only known to lie between two visits. And the event rate often depends on a quantity that the same model describes, for example a marker or a drug concentration.

NoLimits has no built-in outcome type for events. This tutorial shows how to write event models with what the package offers: `censored(...)` of a Weibull distribution, a small outcome distribution of your own, and Poisson rows. A built-in outcome type is proposed in [issue #4](https://github.com/manuhuth/NoLimits.jl/issues/4). The proposal is open, and the package does not have such a type yet.

## What You Will Learn

- Fit exact and right-censored event times with `censored(Weibull(...))`.
- Write an outcome distribution that also covers interval censoring and late entry.
- Let the event rate depend on a marker, with a sum over fixed time points.
- Let the event rate depend on a drug concentration, with the cumulative hazard as a state of the ODE (ordinary differential equation).
- Choose an estimator, and see why few marker values per person are a problem for `Laplace`.
- Simulate event times and compare them with the data.

## Terms and Likelihood

- The **hazard** $h(t)$ is the event rate at time $t$ among persons without an event so far.
- The **cumulative hazard** $H(t) = \int_0^t h(s)\,ds$ is its integral. The probability of no event until $t$ is $e^{-H(t)}$.
- **Right-censored**: no event until the end of the observation.
- **Interval-censored**: the event happened between two known times.
- **Late entry**: a person is observed only from a time $a > 0$ on, and only because no event happened before $a$.

One data record describes one interval from `start` to `stop`. With $\Delta H = H(\text{stop}) - H(\text{start})$, its contribution to the log-likelihood is [klein2003survival](@cite):

| What is known about the interval | Contribution |
| --- | --- |
| no event | $-\Delta H$ |
| event exactly at `stop` | $\log h(\text{stop}) - \Delta H$ |
| event somewhere in the interval | $\log\left(1 - e^{-\Delta H}\right)$ |

All these formulas assume that censoring and late entry carry no information about the event time, given the covariates in the model. For late entry in a model with random effects this does not hold, see the warning in Step 3. If persons leave a study because they are about to have the event, the estimates are biased.

## Step 1: Exact and Right-Censored Times

This is the simplest case. The hazard has a closed form, and nothing in it changes with time except the baseline. We use the Weibull hazard with a treatment effect,

```math
h(t) = e^{l_0 + b\,\mathrm{arm}}\; k\, t^{k-1},
\qquad H(t) = e^{l_0 + b\,\mathrm{arm}}\; t^k .
```

In `Distributions.jl` this is `Weibull(k, lambda)` with `lambda = exp(-(l0 + b_arm * arm) / k)`. The event time itself is the outcome. `fu` is the end of follow-up of the person. A person without an event gets `T_event = fu`. A value equal to `upper` contributes the probability of no event until then, and a smaller value contributes the density.

```julia
using NoLimits
using CairoMakie
using DataFrames
using Distributions
using LinearAlgebra
using Random
using Statistics

model_weibull = @Model begin
    @fixedEffects begin
        l0 = RealNumber(-4.0)
        k = RealNumber(1.3, scale=:log)
        b_arm = RealNumber(-0.7)
    end

    @covariates begin
        t = Covariate()
        arm = ConstantCovariate()
        fu = ConstantCovariate()
    end

    @formulas begin
        lambda = exp(-(l0 + b_arm * arm) / k)
        T_event ~ censored(Weibull(k, lambda); upper=fu)
    end
end

n = 300
weibull_df = DataFrame(
    ID=1:n,
    t=0.0,
    arm=repeat([0.0, 1.0], n ÷ 2),
    fu=12 .+ 12 .* rand(Xoshiro(1), n),
    T_event=0.0,
)

dm_weibull = simulate_data_model(
    DataModel(model_weibull, weibull_df; primary_id=:ID, time_col=:t);
    rng=Xoshiro(2),
)
res_weibull = fit_model(dm_weibull, NoLimits.MLE())
NoLimits.summarize(res_weibull)
```

There is one row per person, and its time `t` is not used. The model has no random effects, so the estimator is `MLE`. For an event that happened before the first visit, `lower` works in the same way: a value equal to `lower` contributes the probability of an event until then.

`censored(...)` cannot describe an event between two visits or late entry. The next step can.

## Step 2: Interval Censoring and Late Entry

An outcome distribution of your own needs a type and a `logpdf` method. The following one implements the table above. It gets the hazard at `stop` and the difference of the cumulative hazard. The outcome is a code: 0 for no event, 1 for an event exactly at `stop`, 2 for an event somewhere in the interval.

```julia
struct EventInterval{T<:Real} <: ContinuousUnivariateDistribution
    h::T     # hazard at the end of the interval
    dH::T    # cumulative hazard over the interval
end
EventInterval(h, dH) = EventInterval(promote(h, dH)...)

function Distributions.logpdf(d::EventInterval, y::Real)
    y == 0 && return -d.dH
    y == 1 && return log(d.h) - d.dH
    y == 2 && return log(-expm1(-d.dH))
    return oftype(d.dH, -Inf)
end
Distributions.minimum(::EventInterval) = 0.0
Distributions.maximum(::EventInterval) = 2.0
Distributions.insupport(::EventInterval, y::Real) = y in (0, 1, 2)
```

The time column of the data is `stop`, so `t` in the formulas is the end of the interval:

```julia
model_interval = @Model begin
    @fixedEffects begin
        l0 = RealNumber(-4.0)
        k = RealNumber(1.3, scale=:log)
        b_arm = RealNumber(-0.7)
    end

    @covariates begin
        t = Covariate()
        start = Covariate()
        arm = ConstantCovariate()
    end

    @formulas begin
        rate = exp(l0 + b_arm * arm)
        ev ~ EventInterval(rate * k * t^(k - 1), rate * (t^k - start^k))
    end
end
```

Most persons need one row. A person with an event between two visits needs two rows: one without an event until the last visit before it, and one for the interval that contains it.

| Observation | Rows (`start`, `stop`, `ev`) |
| --- | --- |
| followed from 0 to 18 without an event | (0, 18, 0) |
| event exactly at 7.4 | (0, 7.4, 1) |
| no event at the visit at 6, event found at the visit at 9 | (0, 6, 0), (6, 9, 2) |
| entered at 4, event exactly at 7.4 | (4, 7.4, 1) |

We simulate 400 persons who enter at a random time between 0 and 6. In the first half the event time is known exactly. The second half is seen only at visits every 3 time units after entry.

```julia
function interval_rows(rng, id; l0=-4.0, k=1.3, b_arm=-0.7)
    arm = Float64(isodd(id))
    entry = 6 * rand(rng)
    # event time of a person who has no event until entry
    T = (entry^k + randexp(rng) / exp(l0 + b_arm * arm))^(1 / k)
    stop = entry + 18
    row(a, b, ev) = (ID=id, t=b, start=a, arm=arm, ev=ev)
    T > stop && return [row(entry, stop, 0)]
    id <= 200 && return [row(entry, T, 1)]
    before = entry + 3 * floor((T - entry) / 3)
    last_row = row(before, before + 3, 2)
    return before > entry ? [row(entry, before, 0), last_row] : [last_row]
end

rng = Xoshiro(3)
interval_df = DataFrame(reduce(vcat, [interval_rows(rng, id) for id in 1:400]))

dm_interval = DataModel(model_interval, interval_df; primary_id=:ID, time_col=:t)
res_interval = fit_model(dm_interval, NoLimits.MLE())
NoLimits.summarize(res_interval)
```

!!! warning "Late entry must be in the data"
    With `start = 0` for a person who entered at time 4, the model counts 4 time units in which this person could not have had an observed event. The estimated hazard is then too low.

## Step 3: A Hazard That Depends on a Marker

In a **joint model** a marker is measured with error at a few visits, and the hazard depends on its true current value [rizopoulos2012joint](@cite). Here the marker is a line with a random intercept and a random slope:

```math
m_i(t) = e_{0i} + e_{1i}\,t,
\qquad h_i(t) = e^{l_0 + \alpha\, m_i(t)}\; k\, t^{k-1}.
```

$H$ now has no closed form. It can be replaced by a weighted sum over fixed time points, the **nodes**: $H(T) \approx \sum_j w_j\, h(t_j)$. If the last node is the end of the interval, the contributions of an exact and of a right-censored time are those of Poisson counts with mean $w_j h(t_j)$. The count is 1 at the last node if the event happened there, and 0 at every other node [holford1980analysis](@cite). So each node becomes one data row with a `Poisson` outcome, and no outcome type of your own is needed.

A Gauss-Radau rule has its last node at the end of the interval [golub1973modified](@cite). The helper below builds the rule and the rows of one person:

```julia
# nodes and weights on (0, 1], the last node is 1
function radau_rule(K)
    b = [j / sqrt(4j^2 - 1) for j in 1:(K - 1)]
    d = (SymTridiagonal(zeros(K - 1), b[1:(K - 2)]) - I(K - 1)) \ [zeros(K - 2); b[K - 1]^2]
    E = eigen(SymTridiagonal([zeros(K - 1); 1 + d[end]], b))
    return (E.values .+ 1) ./ 2, E.vectors[1, :] .^ 2
end

# status: 1 = event exactly at `stop`, 0 = no event until `stop`
function node_rows(stop, status; start=0.0, K=10, power=1)
    s, w = radau_rule(K)
    len = stop - start
    return DataFrame(
        t=start .+ len .* s .^ power,
        w=len .* power .* s .^ (power - 1) .* w,
        ev=[zeros(Int, K - 1); status],
    )
end
```

`start` splits a follow-up into intervals. In a hazard without random effects it also covers late entry, as in Step 2. With `power = 3` the nodes are placed more densely after `start`. This is needed for a Weibull baseline: for `k < 1` the hazard is infinite at time 0, and for other values that are not whole numbers it is not smooth there. Without the denser nodes the log-likelihood has a visible error, above all for `k < 1`.

!!! warning "Late entry and random effects (Steps 3 to 5)"
    A person who enters late is in the data only because no event happened before. Persons with a high hazard are therefore rarer at entry than in the population, so their random effects do not have the distribution in `@randomEffects`. The likelihood must be divided by the probability of no event until entry, averaged over the random effects. None of the rows on this page does this: a `start` above 0 on the first row of a person gives a wrong likelihood if the hazard has random effects, both with node rows and with the ODE state of Step 4. All data of this page start at time 0, except in Step 2, which has no random effects.

The model has two outcomes, the marker `y` and the counts `ev`. `max(t, 1e-8)` avoids an infinite hazard on the marker rows at time 0.

```julia
model_joint = @Model begin
    @fixedEffects begin
        b0 = RealNumber(2.5)
        b1 = RealNumber(-0.05)
        w0 = RealNumber(0.8, scale=:log)
        w1 = RealNumber(0.05, scale=:log)
        sigma = RealNumber(0.35, scale=:log)
        l0 = RealNumber(-2.5)
        k = RealNumber(1.3, scale=:log)
        alpha = RealNumber(-0.6)
    end

    @covariates begin
        t = Covariate()
        w = Covariate()
    end

    @randomEffects begin
        e0 = RandomEffect(Normal(b0, w0); column=:ID)
        e1 = RandomEffect(Normal(b1, w1); column=:ID)
    end

    @formulas begin
        m = e0 + e1 * t
        h = exp(l0 + alpha * m) * k * max(t, 1e-8)^(k - 1)
        y ~ Normal(m, sigma)
        ev ~ Poisson(w * h)
    end
end
```

To simulate a study we need event times from this hazard. The event happens when the cumulative hazard reaches a random number from the standard exponential distribution [bender2005generating](@cite). `draw_event_time` finds this time on a fine grid and works for any hazard. Step 6 uses the same two functions again.

```julia
function draw_event_time(rng, hazard, stop; n=2000)
    grid = stop .* range(0, 1; length=n + 1) .^ 2
    target, H = randexp(rng), 0.0
    for i in 1:n
        len = grid[i + 1] - grid[i]
        dH = len * hazard(grid[i] + len / 2)
        H + dH >= target && return (grid[i] + (target - H) / dH * len, 1)
        H += dH
    end
    return (stop, 0)
end

# one simulated study; fu holds the planned end of follow-up of every person
function simulate_study(rng, p, fu)
    persons = map(eachindex(fu)) do i
        e0, e1 = p.b0 + p.w0 * randn(rng), p.b1 + p.w1 * randn(rng)
        hazard(s) = exp(p.l0 + p.alpha * (e0 + e1 * s)) * p.k * s^(p.k - 1)
        time, status = draw_event_time(rng, hazard, fu[i])
        (ID=i, fu=fu[i], e0=e0, e1=e1, time=time, status=status, y0=e0 + p.sigma * randn(rng))
    end
    return DataFrame(persons)
end

truth = (b0=2.5, b1=-0.05, w0=0.8, w1=0.05, sigma=0.35, l0=-2.5, k=1.3, alpha=-0.6)
rng = Xoshiro(4)
study = simulate_study(rng, truth, 12 .+ 9 .* rand(rng, 300))
```

The data set gets one row per marker value and ten node rows per person. A row leaves the other outcome `missing`, and a marker row has weight 0. Marker values after the event do not exist.

```julia
function joint_data(rng, study, sigma; visits=[0.0, 2.0, 6.0, 12.0, 18.0], K=10)
    parts = map(eachrow(study)) do p
        v = filter(<(p.time), visits)
        y = [s == 0 ? p.y0 : p.e0 + p.e1 * s + sigma * randn(rng) for s in v]
        marker = DataFrame(t=v, w=0.0, ev=missing, y=y)
        nodes = node_rows(p.time, p.status; K=K, power=3)
        nodes.y .= missing
        insertcols!(vcat(marker, nodes), 1, :ID => p.ID)
    end
    return sort!(reduce(vcat, parts), [:ID, :t])
end

rng_marker = copy(rng)
joint_df = joint_data(rng, study, truth.sigma)
dm_joint = DataModel(model_joint, joint_df; primary_id=:ID, time_col=:t)
res_joint = fit_model(dm_joint, NoLimits.Laplace())
NoLimits.summarize(res_joint)
```

`Poisson` is a standard family, so `FOCEI` accepts this model too:

```julia
res_focei = fit_model(dm_joint, NoLimits.FOCEI())
```

On these rows `FOCEI` is slower than `Laplace`.

Three points need attention:

- **Number of nodes.** Fit again with twice the nodes. If the log-likelihood (after the correction below) or the estimates change visibly, use more. A hazard with sharp peaks, for example after each dose of a rapidly absorbed drug, needs separate node rows for each dose interval: call `node_rows` once per interval, with `status = 0` in all but the last.
- **Value of the log-likelihood.** Every event adds the logarithm of the weight of its last node. This constant does not depend on the parameters, so estimates and standard errors are unaffected. Subtract it before you compare the value with another program or another number of nodes:

```julia
events = coalesce.(joint_df.ev, 0) .== 1
loglik = get_marginal_likelihood(res_joint) - sum(log, joint_df.w[events])
```

Too few or badly placed nodes give no error message, so make the comparison with twice the nodes. `rng_marker` below is a copy of the random number generator from before the data were built, so both data sets hold the same marker values:

```julia
function corrected_loglik(res, df)
    events = coalesce.(df.ev, 0) .== 1
    return get_marginal_likelihood(res) - sum(log, df.w[events])
end

joint_df20 = joint_data(copy(rng_marker), study, truth.sigma; K=20)
dm_joint20 = DataModel(model_joint, joint_df20; primary_id=:ID, time_col=:t)
res_joint20 = fit_model(dm_joint20, NoLimits.Laplace())
(nodes10=corrected_loglik(res_joint, joint_df), nodes20=corrected_loglik(res_joint20, joint_df20))
```

- **Interval-censored events do not fit this form**, because their contribution is not that of Poisson counts. Use the outcome type of Step 2 with the ODE state of Step 4.

## Step 4: A Hazard That Depends on a Drug Concentration

In an ODE model the cumulative hazard can be one more state with $dH/dt = h(t)$. Then the outcome type of Step 2 covers all kinds of records. The model below describes a drug that is absorbed from a depot and lowers the event rate. Time is in days.

```julia
model_pk = @Model begin
    @fixedEffects begin
        lka = RealNumber(1.0)
        lcl = RealNumber(3.0)
        lv = RealNumber(3.0)
        w_cl = RealNumber(0.3, scale=:log)
        sigma = RealNumber(0.3, scale=:log)
        l0 = RealNumber(-1.5)
        beta = RealNumber(-0.5)
    end

    @covariates begin
        t = Covariate()
        start = Covariate()
    end

    @randomEffects begin
        ecl = RandomEffect(Normal(lcl, w_cl); column=:ID)
    end

    @preDifferentialEquation begin
        ka = exp(lka)
        ke = exp(ecl - lv)
        V = exp(lv)
    end

    @DifferentialEquation begin
        D(depot) ~ -ka * depot
        D(central) ~ ka * depot - ke * central
        D(H) ~ exp(l0 + beta * central / V)
    end

    @initialDE begin
        depot = 0.0
        central = 0.0
        H = 0.0
    end

    @formulas begin
        conc = central(t) / V
        y ~ Normal(conc, sigma)
        ev ~ EventInterval(exp(l0 + beta * conc), H(t) - H(start))
    end
end
```

The data need dose rows (`EVID = 1`, see [Data Model Construction](../data-model-construction.md)), concentration rows and event rows. We simulate 120 persons with a dose of 100 every day for 14 days. The concentration is measured on days 0.1, 1, 3.2 and 7. In odd persons the event time is known exactly. In even persons it is only known to the day. A concentration that was measured shows that the person had no event until then, so the interval of such a person must start at the last measurement if that is later than the start of the day. Otherwise the likelihood is wrong.

```julia
# concentration after daily doses, as a sum over the doses given so far
function concentration(s, ke; ka=exp(1.0), V=exp(3.0), dose=100.0)
    return sum(0.0:13.0) do d
        s > d ? dose * ka / (V * (ka - ke)) * (exp(-ke * (s - d)) - exp(-ka * (s - d))) : 0.0
    end
end

function pk_rows(rng, id)
    ke = exp(0.3 * randn(rng))
    hazard(s) = exp(-1.5 - 0.5 * concentration(s, ke))
    time, status = draw_event_time(rng, hazard, 14.0)
    row(; t, start=0.0, y=missing, ev=missing, EVID=0, AMT=0.0, CMT=missing) =
        (; ID=id, t, start, y, ev, EVID, AMT, CMT, RATE=0.0)
    sampled = [s for s in (0.1, 1.0, 3.2, 7.0) if s < time]
    day = floor(time)
    lower = max(day, maximum(sampled; init=0.0))   # no event until here
    events = if status == 0 || isodd(id)
        [row(t=time, ev=status)]
    elseif lower == 0
        [row(t=1.0, ev=2)]
    else
        [row(t=lower, ev=0), row(t=day + 1, start=lower, ev=2)]
    end
    stop = last(events).t
    doses = [row(t=d, EVID=1, AMT=100.0, CMT="depot") for d in 0.0:13.0 if d < stop]
    concs = [row(t=s, y=concentration(s, ke) + 0.3 * randn(rng)) for s in sampled]
    return DataFrame([doses; concs; events])
end

rng = Xoshiro(5)
pk_df = sort!(reduce(vcat, [pk_rows(rng, id) for id in 1:120]), [:ID, :t])
dm_pk = DataModel(model_pk, pk_df; primary_id=:ID, time_col=:t, evid_col=:EVID)
res_pk = fit_model(dm_pk, NoLimits.Laplace())
NoLimits.summarize(res_pk)
```

**ODE state or nodes?** Both give the same likelihood up to numerical error. Node rows also work with a state such as `central(t)` in the hazard.

- Use the ODE state if some events are interval-censored, or if the ODE is nonlinear anyway.
- Use nodes if the marker or the concentration has a closed form without `H`. With the default settings an extra nonlinear state such as `H` forces the numerical solver for the whole system, and that is slower. Nodes also allow `FOCEI`.
- With a Weibull baseline in the ODE, write `max(t, 1e-8)^(k - 1)`. Without it the right-hand side can be infinite at time 0 and the fit stops at the start.

Some events are not random in this sense: the event is that a state of the model crosses a level, for example a concentration that falls below a threshold. Such a model needs no hazard. [`crossing_time`](@ref) computes the time from the solution of the ODE.

## Step 5: Choose an Estimator

| Outcome | Accepted by | Refused by |
| --- | --- | --- |
| `censored(Weibull(...))` | `MLE` and `MAP` without random effects; `Laplace`, `GHQuadrature`, `SAEM`, `MCEM`, `VEM` with random effects | `FOCEI`, `FOCE` |
| your own type, such as `EventInterval` | the same | `FOCEI`, `FOCE` |
| `Poisson` rows | the same, and `FOCEI`, `FOCE` | - |

`FOCEI` and `FOCE` need the expected information of the outcome family. The package has it for a fixed list of families, and `Poisson` is on it. For other outcomes they stop with an error. `MAP` also needs a prior on at least one fixed effect.

### Few marker values or few events per person

`Laplace`, `FOCEI` and `FOCE` approximate the integral over the random effects by a normal curve around the most likely values of each person. This is accurate if the data of a person determine the random effects well. With one or two noisy marker values they do not. The marker values then leave a wide range of possible random effects, and the event term, which is exponential in them, makes the curve asymmetric. The error can go into the association `alpha`, which then tends to come out too large in absolute value. The fit still reports convergence.

The problem grows with the measurement error of the marker and with the strength of the association. With the data of Step 3 it is small. `GHQuadrature` evaluates the integral at several points per random effect, so its error can be checked. The next example is harder: at most two marker values per person, twice the measurement error, and a stronger association.

```julia
hard = merge(truth, (sigma=0.7, l0=-1.2, alpha=-1.1))
rng = Xoshiro(7)
sparse_study = simulate_study(rng, hard, 12 .+ 9 .* rand(rng, 300))
sparse_df = joint_data(rng, sparse_study, hard.sigma; visits=[0.0, 6.0])
dm_sparse = DataModel(model_joint, sparse_df; primary_id=:ID, time_col=:t)

res_laplace = fit_model(dm_sparse, NoLimits.Laplace())
res_ghq = fit_model(dm_sparse, NoLimits.GHQuadrature(level=(e0=9, e1=9)))

DataFrame(
    method=["Laplace", "GHQuadrature"],
    alpha=[get_params(r; scale=:untransformed).alpha for r in (res_laplace, res_ghq)],
    loglik=[get_marginal_likelihood(r) for r in (res_laplace, res_ghq)],
)
```

`Laplace` gives the larger absolute value of `alpha` here. A quadrature fit with 15 instead of 9 points per random effect agrees with the one above, so the difference comes from `Laplace`.

`level` sets the number of points per random effect. A random effect that is not named in `level` gets one point, which is the Laplace approximation, so name all of them. Repeat the fit with more points and keep the larger number if the estimates change by more than a small part of their standard errors. The cost is the product of the numbers, so this works for up to about three random effects per person. With more random effects use `SAEM` or `MCEM`, which sample them instead.

The same problem occurs with a **frailty**, a random effect that only multiplies the hazard. With at most one event per person the data say almost nothing about its standard deviation, and `Laplace` can return a value that is far too large. Use `GHQuadrature` with many points for the frailty, for example `level = (e0=3, e1=3, z=15)` for a frailty `z`. Do not interpret a frailty at all if there are few events and no person has more than one.

## Step 6: Simulate Events for a Visual Check

`simulate_data` and `plot_vpc` keep the rows and times of the data. This is right for a marker, but not for events:

- For `censored(Weibull(...))` the outcome is the event time, so `simulate_data` draws event times. The column `fu` must hold the planned end of follow-up for every person, also for those with an event.
- For event codes and Poisson rows a draw only says whether an event happened at the time that is already in the data. This is not a simulated study. `EventInterval` has no `rand` method for this reason, and `simulate_data` stops with an error.

!!! warning "Marker panels of `plot_vpc` in joint models"
    `plot_vpc` also draws marker values at visits after the simulated person would have had the event. If the hazard depends on the marker, the band can miss the data although the model is right. Do not reject a joint model because of this panel alone.

Instead, draw new event times from the fitted model with `simulate_study` of Step 3. The curves to compare are Kaplan-Meier curves. They estimate the share of persons without an event over time and account for censoring [kaplan1958nonparametric](@cite).

```julia
function kaplan_meier(time, status, grid)
    S = ones(length(grid))
    for u in unique(time[status .== 1])
        S[grid .>= u] .*= 1 - count((time .== u) .& (status .== 1)) / count(>=(u), time)
    end
    return S
end

# one curve for each third of the first marker value
function curves_by_third(s, grid)
    cuts = quantile(s.y0, [1 / 3, 2 / 3])
    third = 1 .+ (s.y0 .> cuts[1]) .+ (s.y0 .> cuts[2])
    return [kaplan_meier(s.time[third .== j], s.status[third .== j], grid) for j in 1:3]
end

grid = range(0, 20; length=81)
theta = get_params(res_joint; scale=:untransformed)
rng = Xoshiro(6)
simulated = [curves_by_third(simulate_study(rng, theta, study.fu), grid) for _ in 1:200]
observed = curves_by_third(study, grid)

fig = Figure(size=(900, 300))
for j in 1:3
    ax = Axis(
        fig[1, j];
        title="Third $j of the first marker value", xlabel="Time", ylabel="Share without event",
        limits=(nothing, (0, 1)),
    )
    band_at(q) = [quantile([c[j][g] for c in simulated], q) for g in eachindex(grid)]
    band!(ax, grid, band_at(0.05), band_at(0.95); color=(:steelblue, 0.3))
    stairs!(ax, grid, observed[j]; step=:post, color=:black)
end
fig
```

The line is the observed curve. The band holds the middle 90 % of the curves from 200 simulated studies. How to read it:

- **Look at groups, not only at one curve for all persons.** A model without the marker effect can fit the curve of all persons well, because its baseline adapts. Curves by the first marker value show the missing effect. For a drug model or a trial, also group by dose or treatment.
- **The planned end of follow-up must be known.** It is `fu` here. If it is only known for persons without an event, do not replace it by the largest time in the data. Simulated persons are then followed longer than real ones, and the band is too narrow at late times.
- **Drug models need the planned doses.** A simulated person can live event-free beyond the observed event, and then needs the doses that would have followed.
- **It is a rough check.** The parameters come from the same data, so the observed curve lies in the band more often than in new data. A curve outside is a warning, a curve inside is no proof.

For an ODE model compute the hazard of the simulated person on a time grid and pass it to `draw_event_time` in the same way.

## When Not to Use These Models

- The event stops the marker measurement, but the marker is not part of the hazard and is not of interest. Then a model for the event times alone is enough.
- Censoring depends on the coming event in a way that the model does not describe. None of the likelihoods above corrects this.
- There are only a few events. The number of events, not the number of persons or rows, limits how many hazard parameters can be estimated. The node rows add no information.

## Where to go next

- [Copula Random Effects (Laplace)](mixed-effects-copula-random-effects-laplace.md) - the next tutorial.
- [GH Quadrature](../estimation/ghquadrature.md) - the options of `level`.
- [`@formulas`](../model-building/formulas.md) - outcome distributions and what each estimator needs from them.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.

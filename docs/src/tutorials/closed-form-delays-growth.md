# Delays and Growth Curves Without a Numerical Solver (FOCEI)

Some differential equations have a known solution. You can then write the solution
directly in `@formulas`, and the fit needs no numerical solver for ordinary differential
equations (ODEs). This tutorial does this for a delayed absorption with several doses, for
the elimination of a drug by a saturable enzyme, and for two growth curves. All data are
simulated, so the page shows how to write the models and does not compare methods.

## What You Will Learn

- Replace a chain of transit compartments by a formula in which the chain length `n` is a
  real number that is estimated.
- Pass the dose times and amounts of every subject to a formula.
- Write Michaelis-Menten elimination after bolus doses with the Lambert W function.
- Write logistic and Gompertz growth as formulas.
- Recognize when these formulas must not be used.

## Part 1: A Transit Chain of Real-Number Length

### The formula

In a chain of `n` transit compartments, every compartment passes its content on with the
same rate `b`. The time that a molecule needs to pass the chain then has a gamma
distribution with shape `n` and rate `b`. Its mean is the mean transit time `mtt = n / b`.
The gamma distribution also exists when `n` is not a whole number. So `n` can be estimated
like any other parameter, and no search over chains of different lengths is needed.
[savic2007transit](@citet) introduced a transit model of this kind for drug absorption.

After the chain, the drug enters an absorption compartment. It leaves this compartment with
the rate constant `ka` and reaches the central compartment, from which it is eliminated with
the rate constant `ke`. For one dose of size 1 at time zero, the amount in the central
compartment is

```math
A(t) = \frac{k_a}{k_a - k_e}\,\bigl(G(t; k_e) - G(t; k_a)\bigr), \qquad
G(t; r) = \int_0^t \frac{b^n s^{n-1} e^{-b s}}{\Gamma(n)}\, e^{-r (t - s)}\, ds .
```

The integral `G` can be written as a series with positive terms only. Its form depends on
whether `r` is smaller or larger than `b`:

```math
G(t; r) = \frac{(b t)^n}{\Gamma(n + 1)} \times
\begin{cases}
e^{-b t} \displaystyle\sum_{j \ge 0} \frac{z^j}{(n + 1) \cdots (n + j)} & z = (b - r)\,t \ge 0,\\[2ex]
e^{-r t} \displaystyle\sum_{j \ge 0} \frac{y^j}{j!}\, \frac{n}{n + j} & y = (r - b)\,t > 0 .
\end{cases}
```

The equations are linear in the amounts. The solution for several doses is therefore the sum
of the solutions for the single doses.

!!! note "Other definitions of the chain length"
    Some papers and programs use the rate `(N + 1) / mtt` for a chain of length `N`. Their
    `N` is the `n` of this page minus 1. Convert the value before you compare estimates.

### The model

The helper `gamma_exp` computes `G`. For large arguments it uses the limit of the series,
because the sum itself would overflow. The number of terms is limited, so a parameter that
is not a number cannot cause an endless loop. The series is written out because the gradient
of the likelihood needs the derivative with respect to `n`, and `cdf(Gamma(...), t)` from
Distributions does not provide it. The gamma function comes from the package
SpecialFunctions, which you may have to add to your environment.

```julia
using NoLimits
using DataFrames
using Distributions
using Random
using SpecialFunctions: loggamma

model = @Model begin
    @helpers begin
        # Gamma density (shape n, rate b) times exp(-r * (t - s)), integrated over s from 0 to t
        function gamma_exp(t, n, b, r)
            z = (b - r) * t
            z > 60 + 4 * n && return exp(-r * t - n * log(1 - r / b))
            lead = n * log(b * t) - loggamma(n + 1)
            a = one(z)
            s = one(z)
            if z >= 0
                for j in 1:2000
                    a *= z / (n + j)
                    s += a
                    a < 1.0e-20 * s && break
                end
                return exp(lead - b * t) * s
            end
            y = -z
            if y > 60 + 4 * n
                for j in 1:20
                    a *= (j - n) / y
                    s += a
                end
                return exp(lead - b * t) * n / y * s
            end
            for j in 1:2000
                a *= y / j
                c = a * n / (n + j)
                s += c
                j > y && c < 1.0e-20 * s && break
            end
            return exp(lead - r * t) * s
        end

        # Amount in the central compartment after one dose of size 1 at time zero
        function transit_amount(t, n, mtt, ka, ke)
            b = n / mtt
            return ka / (ka - ke) * (gamma_exp(t, n, b, ke) - gamma_exp(t, n, b, ka))
        end

        # Sum over all doses that were given before time t
        function transit_doses(t, times, amounts, n, mtt, ka, ke)
            total = zero(n * mtt * ka * ke)
            for i in eachindex(times, amounts)
                if t > times[i]
                    total += amounts[i] * transit_amount(t - times[i], n, mtt, ka, ke)
                end
            end
            return total
        end
    end
    @fixedEffects begin
        n = RealNumber(4.0, scale = Logit(0.3, 30.0))
        tmtt = RealNumber(log(1.5))
        tka = RealNumber(log(1.5))
        tcl = RealNumber(log(4.0))
        tv = RealNumber(log(40.0))
        ω_mtt = RealNumber(0.3, scale = :log)
        ω_ka = RealNumber(0.3, scale = :log)
        ω_cl = RealNumber(0.3, scale = :log)
        ω_v = RealNumber(0.3, scale = :log)
        σ_add = RealNumber(0.05, scale = :log)
        σ_prop = RealNumber(0.2, scale = :log)
    end
    @covariates begin
        t = Covariate()
        dose_times = ConstantCovariate(; constant_on = :ID)
        dose_amounts = ConstantCovariate(; constant_on = :ID)
    end
    @randomEffects begin
        log_mtt = RandomEffect(Normal(tmtt, ω_mtt); column = :ID)
        log_ka = RandomEffect(Normal(tka, ω_ka); column = :ID)
        log_cl = RandomEffect(Normal(tcl, ω_cl); column = :ID)
        log_v = RandomEffect(Normal(tv, ω_v); column = :ID)
    end
    @formulas begin
        v = exp(log_v)
        ke = exp(log_cl) / v
        c = transit_doses(t, dose_times, dose_amounts, n, exp(log_mtt), exp(log_ka), ke) / v
        y ~ Normal(c, sqrt(σ_add^2 + (σ_prop * c)^2))
    end
end
```

The scale `Logit(0.3, 30.0)` keeps `n` between 0.3 and 30. The parameter `n` has no random
effect: it is the same for all subjects.

### Data with individual doses

A model without `@DifferentialEquation` has no compartments, so the data have no dose rows.
Instead, every row holds the dose times and the dose amounts of its subject as two vectors.
Sort the dose times in ascending order. As in the ODE models of the package, an observation
at the time of a dose counts as taken before that dose.

```julia
rng = Random.Xoshiro(1)
df = DataFrame(
    ID = Int[], t = Float64[], dose_times = Vector{Float64}[],
    dose_amounts = Vector{Float64}[], y = Float64[]
)
for id in 1:30
    times = [0.0, 24.0 + 2.0 * rand(rng), 48.0 + 2.0 * rand(rng)]
    amounts = [400.0, 400.0, id <= 15 ? 400.0 : 200.0]
    first_day = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0]
    third_day = times[3] .+ [1.0, 2.0, 4.0, 8.0, 24.0]
    for t in vcat(first_day, third_day)
        push!(df, (id, t, times, amounts, 0.0))
    end
end

template = DataModel(model, df; primary_id = :ID, time_col = :t)
truth = copy(NoLimits.get_params(template; scale = :untransformed))
truth.n = 2.8
truth.tmtt = log(1.0)
truth.tka = log(1.0)
truth.tcl = log(5.0)
truth.tv = log(50.0)
truth.σ_prop = 0.1
df.y = simulate_data(template; theta_untransformed = truth, rng = Random.Xoshiro(2)).y
dm = DataModel(model, df; primary_id = :ID, time_col = :t)
```

The data are simulated with `n = 2.8`, a value that no chain of whole compartments has. The
start values in `@fixedEffects` differ from the values of the simulation.

### Fit from several starts

FOCEI stands for first-order conditional estimation with interaction (see
[FOCEI](../estimation/focei.md)). The likelihood of this model can have more than one
optimum, so one start is not enough. [Multistart](../estimation/multistart.md) draws
candidates from the given distributions, keeps the most promising ones, and fits the model
from each of them. The numbers of starts below are small to keep the example short.

```julia
starts = NoLimits.Multistart(;
    dists = (;
        n = Uniform(1.0, 10.0), tmtt = Normal(log(1.5), 0.5), tka = Normal(log(1.5), 0.5),
        tcl = Normal(log(4.0), 0.5), tv = Normal(log(40.0), 0.5),
    ),
    n_draws_requested = 20, n_draws_used = 4
)
res = fit_model(starts, dm, NoLimits.FOCEI())
NoLimits.get_params(res; scale = :untransformed)
```

Compare the runs before you use the result. Several runs should reach the same lowest
objective with nearly the same `n`:

```julia
[
    (
            objective = NoLimits.get_objective(r),
            n = NoLimits.get_params(r; scale = :untransformed).n,
            converged = NoLimits.get_converged(r),
        ) for r in get_multistart_results(res)
]
```

Then look at the uncertainty of `n`. A wide interval, or an estimate close to one of the
bounds 0.3 and 30, means that the data do not determine the chain length:

```julia
uq = compute_uq(res; method = :wald, vcov = :hessian)
get_uq_intervals(uq)
```

!!! warning "Limits of this model"
    - **Estimator.** Use `FOCEI` or `SAEM` (stochastic approximation
      expectation-maximization). `Laplace` is not recommended here: in tests with small
      `n`, its fits often did not converge, and the estimates were worse than those of
      `FOCEI`.
    - **Starts.** Always use several starts. A single run can stop at a worse optimum and
      still be reported as converged.
    - **Early samples.** `n` describes the shape of the rise. It can only be estimated when
      several samples lie in the rise, before the maximum. Without them, `n` can run to its
      upper bound. Then fix `n` with the `constants` keyword of `fit_model`, or use a simpler
      absorption model.
    - **Fast absorption.** When `ka` is much larger than `n / mtt`, the chain hides the
      absorption step. The estimate of `ka` can then be far off although the curve fits well.
    - **Exchanged rates.** The curve stays the same when `ka` and `ke` are exchanged and
      `v` is multiplied by `ke / ka`. Check that the estimated `ka` and `ke` are plausible.

### When a chain is still needed

The formula holds only if all rates are constant in time, the elimination is linear, and the
doses are boluses into the chain. Use a chain of compartments in an ODE instead if

- the delayed signal is a state of the model, for example in a feedback,
- a parameter depends on a covariate that changes over time,
- the elimination after the chain is not linear, or
- the doses are infusions. The formula above does not cover them.

[Vector-Valued ODE States](vector-valued-states.md) shows such a chain. Its length is a whole
number. When the chain is a vector state `s`, a dose into its first compartment needs the
compartment name `CMT = "s[1]"`. A number in the `CMT` column is rejected.

## Part 2: Michaelis-Menten Elimination After Bolus Doses

### The formula

An enzyme that eliminates a drug can be saturated. The concentration `C` then follows the
Michaelis-Menten equation

```math
\frac{dC}{dt} = -\frac{V_m\, C}{K_m + C}, \qquad C(0) = C_0 ,
```

with the maximal rate `vm` (concentration per time) and the concentration `km` at which the
rate is half of the maximum. Its solution uses the Lambert W function
[corless1996lambertw, schnell1997closed](@cite), the inverse of $w \mapsto w e^w$:

```math
C(t) = K_m\, W\bigl(e^{y}\bigr), \qquad
y = \frac{C_0}{K_m} + \log\frac{C_0}{K_m} - \frac{V_m}{K_m}\, t .
```

The number $e^{y}$ overflows for high concentrations. The helper `lambertw_exp` avoids this:
it computes $w = W(e^y)$ from the equivalent equation $w + \log w = y$ with Newton steps.

This equation is not linear. Solutions for single doses must **not** be added up. Instead,
the formula starts again at every dose, from the concentration that is left plus the
concentration that the new dose adds.

### The model

```julia
model_mm = @Model begin
    @helpers begin
        # Solves w + log(w) = y, so that w = W(exp(y))
        function lambertw_exp(y)
            y < -40 && return exp(y)
            w = y > 1 ? y - log(y) : exp(y) / (1 + exp(y))
            for _ in 1:8
                w = w * (1 + y - log(w)) / (1 + w)
            end
            return w
        end

        # Concentration at time t after a start at concentration c0
        mm_bolus(t, c0, vm, km) = km * lambertw_exp(c0 / km + log(c0 / km) - vm / km * t)

        # Starts again at every dose; dose times in ascending order
        function mm_doses(t, times, amounts, v, vm, km)
            c = zero(v * vm * km)
            for i in eachindex(times, amounts)
                t > times[i] || break
                stop = i < length(times) ? min(t, times[i + 1]) : t
                c = mm_bolus(stop - times[i], c + amounts[i] / v, vm, km)
            end
            return c
        end
    end
    @fixedEffects begin
        tv = RealNumber(log(40.0))
        tvm = RealNumber(log(1.5))
        tkm = RealNumber(log(3.0))
        ω_v = RealNumber(0.3, scale = :log)
        ω_vm = RealNumber(0.3, scale = :log)
        σ_add = RealNumber(0.05, scale = :log)
        σ_prop = RealNumber(0.2, scale = :log)
    end
    @covariates begin
        t = Covariate()
        dose_times = ConstantCovariate(; constant_on = :ID)
        dose_amounts = ConstantCovariate(; constant_on = :ID)
    end
    @randomEffects begin
        log_v = RandomEffect(Normal(tv, ω_v); column = :ID)
        log_vm = RandomEffect(Normal(tvm, ω_vm); column = :ID)
    end
    @formulas begin
        c = mm_doses(t, dose_times, dose_amounts, exp(log_v), exp(log_vm), exp(tkm))
        y ~ Normal(c, sqrt(σ_add^2 + (σ_prop * c)^2))
    end
end
```

The dose data have the same form as in Part 1, so the same table can be used:

```julia
template_mm = DataModel(model_mm, df; primary_id = :ID, time_col = :t)
truth_mm = copy(NoLimits.get_params(template_mm; scale = :untransformed))
truth_mm.tv = log(50.0)
truth_mm.tvm = log(1.0)
truth_mm.tkm = log(2.0)
truth_mm.σ_prop = 0.1
df_mm = copy(df)
df_mm.y = simulate_data(template_mm; theta_untransformed = truth_mm, rng = Random.Xoshiro(3)).y
dm_mm = DataModel(model_mm, df_mm; primary_id = :ID, time_col = :t)
res_mm = fit_model(dm_mm, NoLimits.FOCEI())
NoLimits.get_params(res_mm; scale = :untransformed)
```

Both `vm` and `km` can only be estimated when the data contain concentrations above and
below `km`. Far below `km` the elimination is linear, and the data determine only the ratio
`vm / km`.

All dose amounts must be positive. With a first dose of 0, as in a placebo group, `mm_doses` returns the right value, but its derivatives are `NaN`. Leave such doses out of `dose_times` and `dose_amounts`.

The formula is not always the faster choice: with `SAEM` and several doses per subject, the numerical solver can be faster.

Do not use this formula for infusions, for a drug that is absorbed from another compartment,
for models with several compartments, or when linear and saturable elimination act together.
Write these models with `@DifferentialEquation`.

## Part 3: Logistic and Gompertz Growth

Both curves start at the size `y0`, have the growth rate `r`, and approach the final size
`K`:

| Curve | Differential equation | Solution |
| --- | --- | --- |
| Logistic | $x' = r\,x\,(1 - x / K)$ | $x(t) = K / \bigl(1 + (K / y_0 - 1)\, e^{-r t}\bigr)$ |
| Gompertz | $x' = r\,x\,\log(K / x)$ | $x(t) = K \exp\bigl(\log(y_0 / K)\, e^{-r t}\bigr)$ |

The rate `r` does not mean the same in the two curves. Do not compare its values between
them. The logistic curve grows fastest at half of the final size, the Gompertz curve earlier,
at $K / e$ (about 37 % of the final size). This holds if the start value $y_0$ is not above this
size; otherwise the growth is fastest at the start.

```julia
model_growth = @Model begin
    @helpers begin
        logistic(t, y0, K, r) = K / (1 + (K / y0 - 1) * exp(-r * t))
        gompertz(t, y0, K, r) = K * exp(log(y0 / K) * exp(-r * t))
    end
    @fixedEffects begin
        y0 = RealNumber(2.0, scale = :log)
        tK = RealNumber(log(80.0))
        tr = RealNumber(log(0.2))
        ω_K = RealNumber(0.3, scale = :log)
        ω_r = RealNumber(0.3, scale = :log)
        σ = RealNumber(0.2, scale = :log)
    end
    @covariates begin
        t = Covariate()
    end
    @randomEffects begin
        log_K = RandomEffect(Normal(tK, ω_K); column = :ID)
        log_r = RandomEffect(Normal(tr, ω_r); column = :ID)
    end
    @formulas begin
        size = gompertz(t, y0, exp(log_K), exp(log_r))
        y ~ LogNormal(log(size), σ)
    end
end

df_growth = DataFrame([(ID = id, t = t, y = 1.0) for id in 1:30 for t in 0.0:3.0:30.0])
template_growth = DataModel(model_growth, df_growth; primary_id = :ID, time_col = :t)
truth_growth = copy(NoLimits.get_params(template_growth; scale = :untransformed))
truth_growth.y0 = 1.0
truth_growth.tK = log(100.0)
truth_growth.tr = log(0.15)
truth_growth.σ = 0.1
df_growth.y = simulate_data(
    template_growth; theta_untransformed = truth_growth, rng = Random.Xoshiro(4)
).y
dm_growth = DataModel(model_growth, df_growth; primary_id = :ID, time_col = :t)
res_growth = fit_model(dm_growth, NoLimits.FOCEI())
NoLimits.get_params(res_growth; scale = :untransformed)
```

To fit logistic growth, replace `gompertz` by `logistic` in `@formulas`. Nothing else in the
model changes. `K` can only be estimated when some subjects are observed until the growth
slows down.

These formulas hold for constant `r` and `K`. When a treatment changes the growth over time,
or when growth depends on another state, write the model with `@DifferentialEquation`.

## Notes

- **Linear models need no formula by hand.** The package already solves many linear ODE
  models in closed form, for example one compartment with first-order absorption (see
  [Vector-Valued States](../model-building/differential-equation.md#Vector-Valued-States)
  for the rules). Write such a model with `@DifferentialEquation` and event rows.
- **Check your own formulas.** Before you fit with a formula that you derived yourself,
  compare it with a numerical solution of the differential equation for several parameter
  values. `NoLimits.get_helper_funs(model)` returns the helpers of a model, so you can call
  them outside of a fit.
- **Equal rates.** `transit_amount` divides by `ka - ke` and is not defined when the two are
  exactly equal. It loses accuracy when they agree in almost all digits.

## Where to go next

- [Neural Differential Equations (SAEM)](mixed-effects-nn-saem.md) - the next tutorial.
- [Vector-Valued ODE States](vector-valued-states.md) - transit chains as differential
  equations.
- [@helpers](../model-building/helpers.md) - the rules for helper functions.
- [Multistart](../estimation/multistart.md) - fits from several starts.
- [All tutorials](index.md) - the full list, tagged by outcome, model, and estimator.

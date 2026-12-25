using Test
using NoLimits
using DataFrames
using ComponentArrays
using Distributions
using SciMLBase
using DataInterpolations
using LinearAlgebra
using Random
using SentinelArrays: ChainedVector
using ForwardDiff

@testset "row-varying RE capability detection" begin
    df_basic = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        dt = [1.0, 1.0, 1.0, 1.0],
        y = [0.0, 1.0, 0.0, 1.0]
    )

    model_non_ode = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    @test !NoLimits._has_continuous_time_hmm_outcomes(
        model_non_ode, df_basic; primary_id = :ID, time_col = :t
    )
    @test NoLimits._supports_row_varying_re_groups(
        model_non_ode, df_basic; primary_id = :ID, time_col = :t
    )

    model_ode = @Model begin
        @fixedEffects begin
            k = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @DifferentialEquation begin
            D(x1) ~ -k * x1 + η
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    @test !NoLimits._supports_row_varying_re_groups(
        model_ode, df_basic; primary_id = :ID, time_col = :t
    )
    df_occ = DataFrame(person = 1, ID = [1, 1, 2, 2], t = 0.0:3.0, y = [0.0, 1.0, 0.0, 1.0])
    @test_throws r"ID, which varies within primary_id person.*one entry per occasion" DataModel(
        model_ode, df_occ; primary_id = :person, time_col = :t
    )

    model_ct_hmm = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log)
            λ21_r = RealNumber(0.1, scale = :log)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeDiscreteStatesHMM(
                Q,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4]),
                dt
            )
        end
    end

    @test NoLimits._has_continuous_time_hmm_outcomes(
        model_ct_hmm, df_basic; primary_id = :ID, time_col = :t
    )
    @test NoLimits._supports_row_varying_re_groups(
        model_ct_hmm, df_basic; primary_id = :ID, time_col = :t
    )

    model_ct_hmm_helper = @Model begin
        @helpers begin
            make_hmm(Q, p1, p2, dt) = ContinuousTimeDiscreteStatesHMM(
                Q,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4]),
                dt
            )
        end

        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log)
            λ21_r = RealNumber(0.1, scale = :log)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @formulas begin
            λ12 = exp(λ12_r)
            λ21 = exp(λ21_r)
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ make_hmm(Q, p1, p2, dt)
        end
    end

    @test NoLimits._has_continuous_time_hmm_outcomes(
        model_ct_hmm_helper, df_basic; primary_id = :ID, time_col = :t
    )
    @test NoLimits._supports_row_varying_re_groups(
        model_ct_hmm_helper, df_basic; primary_id = :ID, time_col = :t
    )

    model_dt_hmm = @Model begin
        @fixedEffects begin
            p11_r = RealNumber(0.0)
            p22_r = RealNumber(0.0)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            p11 = 1 / (1 + exp(-p11_r))
            p22 = 1 / (1 + exp(-p22_r))
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
            P = [p11 (1 - p11); (1 - p22) p22]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4])
            )
        end
    end

    @test !NoLimits._has_continuous_time_hmm_outcomes(
        model_dt_hmm, df_basic; primary_id = :ID, time_col = :t
    )
    @test NoLimits._supports_row_varying_re_groups(
        model_dt_hmm, df_basic; primary_id = :ID, time_col = :t
    )
end

@testset "DataModel without events" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age]; constant_on = :ID)
            z = Covariate()
        end

        @randomEffects begin
            η_subj = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @formulas begin
            lin = a + x.Age + z + η_subj + η_year
            y ~ Normal(lin, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3],
        YEAR = [2020, 2020, 2020, 2021, 2021],
        t = [0.0, 1.0, 0.5, 1.5, 2.0],
        Age = [30.0, 30.0, 40.0, 40.0, 50.0],
        z = [1.0, 1.2, 0.8, 0.9, 1.1],
        y = [1.0, 1.1, 0.9, 1.0, 1.2]
    )

    dm_varying = DataModel(
        model, df;
        primary_id = :ID,
        time_col = :t
    )
    @test length(get_individuals(dm_varying)) == 3
    @test length(get_batches(dm_varying)) == 1

    df_ok = DataFrame(
        ID = [1, 1, 2, 2, 3],
        YEAR = [2020, 2020, 2020, 2020, 2021],
        t = [0.0, 1.0, 0.5, 1.5, 2.0],
        Age = [30.0, 30.0, 40.0, 40.0, 50.0],
        z = [1.0, 1.2, 0.8, 0.9, 1.1],
        y = [1.0, 1.1, 0.9, 1.0, 1.2]
    )

    dm = DataModel(
        model, df_ok;
        primary_id = :ID,
        time_col = :t
    )

    @test length(get_individuals(dm)) == 3
    @test all(ind -> ind.callbacks === nothing, get_individuals(dm))

    batches = get_batches(dm)
    @test length(batches) == 2
    @test sort(length.(batches)) == [1, 2]

    ind1 = get_individual(dm, 1)
    @test ind1.series.obs.y == [1.0, 1.1]
    @test ind1.const_cov.x.Age == 30.0
    @test ind1.series.vary.z == [1.0, 1.2]

    # Any Tables.jl table is materialized at the boundary (#259).
    dm_tbl = DataModel(
        model, DataFrames.Tables.columntable(df_ok);
        primary_id = :ID,
        time_col = :t
    )
    @test get_df(dm_tbl) == get_df(dm)
    @test length(get_individuals(dm_tbl)) == length(get_individuals(dm))
    @test get_individual(dm_tbl, 1).series.obs.y == ind1.series.obs.y

    # Later in-place edits of the caller's frame do not reach the DataModel.
    df_edit = copy(df_ok)
    dm_edit = DataModel(model, df_edit; primary_id = :ID, time_col = :t)
    df_edit.t .+= 1.0
    df_edit.y .= 0.0
    @test get_df(dm_edit).t == df_ok.t
    @test get_df(dm_edit).y == df_ok.y

    # The large members sit behind one pointer (#529): a DataModel captured by a closure or
    # boxed in a dynamic call no longer copies ~1 kB. Field access and equality unchanged.
    @test sizeof(typeof(dm)) <= 128
    @test dm.model === get_model(dm) && dm.config === dm.config
    @test propertynames(dm) == (
        :model, :df, :individuals, :pairing, :config, :id_index, :row_groups,
        :re_group_info, :weights, :likelihood_weights, :closed_form_plan, :state_layout, :ode_stiff,
    )
    dm_s = NoLimits._sampling_dm(dm)
    @test dm_s.model === dm.model && dm_s.row_groups === dm.row_groups
    @test dm == dm && dm != dm_edit
end

# Shared across the events and validation-errors testsets below.
const dm_model_age_re = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5)
    end

    @covariates begin
        t = Covariate()
        x = ConstantCovariateVector([:Age])
    end

    @randomEffects begin
        η = RandomEffect(Normal(0.0, 1.0); column = :ID)
    end

    @formulas begin
        lin = a + x.Age + η
        y ~ Normal(lin, σ)
    end
end

@testset "DataModel with events (EVID/AMT/RATE/CMT)" begin
    model = dm_model_age_re

    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        t = [0.0, 0.5, 1.0, 0.0, 1.0],
        EVID = [1, 0, 0, 1, 0],
        AMT = [100.0, 0.0, 0.0, 50.0, 0.0],
        RATE = [0.0, 0.0, 0.0, 0.0, 0.0],
        CMT = [1, 1, 1, 1, 1],
        Age = [30.0, 30.0, 30.0, 40.0, 40.0],
        y = [missing, 1.1, 1.2, missing, 0.9]
    )

    dm = DataModel(
        model, df;
        primary_id = :ID,
        time_col = :t,
        evid_col = :EVID,
        amt_col = :AMT,
        rate_col = :RATE,
        cmt_col = :CMT
    )

    @test length(get_individuals(dm)) == 2
    ind1 = get_individual(dm, 1)
    @test ind1.series.obs.y == [1.1, 1.2]
    @test ind1.callbacks === nothing

    # Without a DE block the dose amounts go nowhere -- warn instead of silently
    # dropping them (#174).
    @test_logs (:warn, r"no @DifferentialEquation") match_mode = :any DataModel(
        model, df;
        primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )

    # A dose row sharing t with a baseline observation is not a duplicate observation (#308).
    df_dose_at_t0 = DataFrame(
        ID = [1, 1, 1], t = [0.0, 0.0, 1.0], EVID = [1, 0, 0],
        AMT = [0.0, 0.0, 0.0], RATE = zeros(3), CMT = [1, 1, 1],
        Age = [30.0, 30.0, 30.0], y = [missing, 1.1, 1.2]
    )
    @test_logs DataModel(
        model, df_dose_at_t0;
        primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    # Two genuine observations at one time still warn.
    df_dup_obs = copy(df_dose_at_t0)
    df_dup_obs.EVID[1] = 0
    df_dup_obs.y[1] = 1.0
    @test_logs (:warn, r"Duplicate") match_mode = :any DataModel(
        model, df_dup_obs;
        primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    # A repeated time at which the outcome is missing on one row is not a duplicate (F43).
    df_dup_obs.y[1] = missing
    @test_logs DataModel(
        model, df_dup_obs;
        primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
end

# Shared valid model + df; only the DataModel(...) kwargs differ across the
# serialization / primary_id / obs_cols testsets that use them.
const dm_model_lin_eta = @Model begin
    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5)
    end

    @covariates begin
        t = Covariate()
    end

    @randomEffects begin
        η = RandomEffect(Normal(0.0, 1.0); column = :ID)
    end

    @formulas begin
        lin = a + η
        y ~ Normal(lin, σ)
    end
end

const dm_df_two_rows = DataFrame(
    ID = [1, 1],
    t = [0.0, 1.0],
    y = [1.0, 1.1]
)

@testset "DataModel serialization config (EnsembleThreads)" begin
    dm = DataModel(
        dm_model_lin_eta, dm_df_two_rows;
        primary_id = :ID,
        time_col = :t,
        serialization = EnsembleThreads()
    )

    @test dm.config.serialization isa EnsembleThreads
end

@testset "DataModel validation errors" begin
    model = dm_model_age_re

    df_missing_time = DataFrame(
        ID = [1, 1],
        Age = [30.0, 30.0],
        y = [1.0, 1.1]
    )
    @test_throws ErrorException DataModel(
        model, df_missing_time; primary_id = :ID, time_col = :t
    )

    df_missing_evid_cols = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        EVID = [1, 0],
        Age = [30.0, 30.0],
        y = [missing, 1.1]
    )
    @test_throws ErrorException DataModel(
        model, df_missing_evid_cols;
        primary_id = :ID,
        time_col = :t,
        evid_col = :EVID
    )

    # Column keywords also accept strings (#255), including on the error paths.
    @test_throws ErrorException DataModel(
        model, df_missing_time; primary_id = "ID", time_col = "t"
    )

    # A non-table input passes through the normalization (#259) and still fails in the
    # schema validation, not with a conversion error.
    @test_throws ErrorException DataModel(
        model, 42; primary_id = :ID, time_col = :t
    )

    # A declared covariate whose column is absent is named at construction (#315).
    df_no_age = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )
    @test_throws "Covariate x is declared as ConstantCovariateVector with column Age" DataModel(
        model, df_no_age; primary_id = :ID, time_col = :t
    )

    # Swapped positional arguments report the argument order, not a phantom column (#315).
    @test_throws "Check the argument order" DataModel(
        df_no_age, model; primary_id = :ID, time_col = :t
    )
end

# Shared no-RE model; also reused by the mixed-type primary_id testset below.
const dm_model_no_re = @Model begin
    @covariates begin
        t = Covariate()
    end

    @fixedEffects begin
        a = RealNumber(1.0)
        σ = RealNumber(0.5)
    end

    @formulas begin
        y ~ Normal(a, σ)
    end
end

@testset "DataModel time_col covariate validation" begin
    model_missing = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    df = dm_df_two_rows

    @test_throws ErrorException DataModel(
        model_missing, df; primary_id = :ID, time_col = :t
    )

    model_bad = @Model begin
        @covariates begin
            t = ConstantCovariate()
        end

        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    @test_throws ErrorException DataModel(model_bad, df; primary_id = :ID, time_col = :t)

    dm = DataModel(dm_model_no_re, df; primary_id = :ID, time_col = :t)
    @test dm isa DataModel

    # A time column declared as DynamicCovariate still gives the row time as `t`.
    model_dyn_t = @Model begin
        @covariates begin
            t = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @fixedEffects begin
            a = RealNumber(0.3)
            b = RealNumber(0.8)
            σ = RealNumber(0.5)
        end

        @formulas begin
            y ~ Normal(a + b * t, σ)
        end
    end
    df_dyn = DataFrame(ID = [1, 1, 1, 2, 2], t = [0.5, 1.5, 2.5, 0.0, 2.0], y = [0.9, 1.6, 2.4, 0.2, 2.1])
    dm_dyn = DataModel(model_dyn_t, df_dyn; primary_id = :ID, time_col = :t)
    ll_ref = sum(logpdf.(Normal.(0.3 .+ 0.8 .* df_dyn.t, 0.5), df_dyn.y))
    θ_dyn = NoLimits.get_params(dm_dyn; scale = :untransformed)
    @test NoLimits.loglikelihood(dm_dyn, θ_dyn, ComponentArray()) ≈ ll_ref rtol = 1.0e-12
    @test nrow(simulate_data(dm_dyn; rng = Random.Xoshiro(1))) == nrow(df_dyn)
end

@testset "DataModel validates RE constant covariates within groups" begin
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age])
        end

        @randomEffects begin
            η_year = RandomEffect(Normal(0.0, abs(x.Age)); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(η_year, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        YEAR = [2020, 2020, 2021, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [30.0, 31.0, 40.0, 40.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df; primary_id = :OBS, time_col = :t)
end

@testset "DataModel errors on invalid constant_on columns" begin
    @test_throws ErrorException @eval @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c = ConstantCovariate(; constant_on = :BADCOL)
        end

        @randomEffects begin
            η = RandomEffect(Normal(c, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end
end

# Shared by the valid and invalid three-RE-grouping testsets below.
const dm_model_three_re = @Model begin
    @fixedEffects begin
        σ = RealNumber(0.5)
    end

    @covariates begin
        t = Covariate()
        c1 = ConstantCovariate(; constant_on = :ID)
        c2 = ConstantCovariate(; constant_on = :SITE)
        c3 = ConstantCovariate(; constant_on = :YEAR)
    end

    @randomEffects begin
        η_id = RandomEffect(Normal(c1, 1.0); column = :ID)
        η_site = RandomEffect(Normal(c2, 1.0); column = :SITE)
        η_year = RandomEffect(Normal(c3, 1.0); column = :YEAR)
    end

    @formulas begin
        y ~ Normal(η_id + η_site + η_year, σ)
    end
end

@testset "DataModel with three RE grouping columns (valid)" begin
    model = dm_model_three_re

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        YEAR = [2020, 2020, 2021, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        c1 = [10.0, 10.0, 20.0, 20.0],
        c2 = [1.0, 1.0, 2.0, 2.0],
        c3 = [0.5, 0.5, 0.8, 0.8],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    info = get_re_group_info(dm)
    @test length(info.values.η_id) == 2
    @test length(info.values.η_site) == 2
    @test length(info.values.η_year) == 2
end

@testset "DataModel with three RE grouping columns (invalid)" begin
    model = dm_model_three_re

    df_bad = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        YEAR = [2020, 2020, 2021, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        c1 = [10.0, 11.0, 20.0, 20.0],
        c2 = [1.0, 1.0, 2.0, 2.0],
        c3 = [0.5, 0.5, 0.8, 0.9],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)
end

@testset "DataModel rejects missing random-effect grouping values" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end
        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, missing, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    err = try
        DataModel(model, df; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    msg = sprint(showerror, err)
    @test occursin("contains missing values", msg)
    @test occursin("drop rows with missing", msg)
    @test occursin("explicit custom level", msg)
end

@testset "DataModel allows year varying within individuals for non-ODE models" begin
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(η_id + η_year, σ)
        end
    end

    # ID=1 spans two years; c_year is constant within each YEAR group.
    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        YEAR = [2020, 2021, 2021, 2020, 2022],
        t = [0.0, 0.5, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 1.2, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test dm isa DataModel
    info = get_re_group_info(dm)
    @test info.values.η_year == [2020, 2021, 2022]
    @test info.index_by_row.η_year == [1, 2, 2, 1, 3]
    @test info.representative_row_by_level.η_year == [1, 2, 5]
    @test info.index_by_individual.η_year.level_ids_obs[1] == [1, 2, 2]
    @test info.index_by_individual.η_year.unique_pos_obs[1] == [1, 2, 2]
    @test info.index_by_individual.η_year.level_ids_obs[2] == [1, 3]
    @test info.index_by_individual.η_year.unique_pos_obs[2] == [1, 2]
    @test info.index_by_individual.η_year.level_ids_all[1] == [1, 2, 2]
    @test info.index_by_individual.η_year.unique_pos_all[2] == [1, 2]
    @test get_re_indices(dm, 1).η_year == [1, 2, 2]
    @test get_re_indices(dm, 2).η_year == [1, 3]
    @test get_re_indices(dm, 1; obs_only = false).η_year == [1, 2, 2]
    # IDs [2, 3]: an integer is a primary-id value first, a position only otherwise (#488)
    dm_s = DataModel(model, DataFrames.transform(df, :ID => (x -> x .+ 1) => :ID); primary_id = :ID, time_col = :t)
    @test get_re_indices(dm_s, 2).η_year == [1, 2, 2]
    @test get_re_indices(dm_s, 3).η_year == [1, 3]
    @test get_re_indices(dm_s, 1).η_year == [1, 2, 2]

    # Event rows do not enter a non-ODE likelihood, so a level seen only on an event
    # row must not turn an individual's RE into a vector (F33).
    θ = get_θ0_untransformed(model.fixed.fixed)
    df_ev = DataFrames.transform(df, :ID => (x -> 0) => :EVID, :ID => (x -> 0.0) => :AMT, :ID => (x -> 0.0) => :RATE, :ID => (x -> 1) => :CMT)
    push!(df_ev, (ID = 2, YEAR = 2025, t = 2.0, y = 0.0, EVID = 1, AMT = 0.0, RATE = 0.0, CMT = 1))
    dm_ev = DataModel(model, df_ev; primary_id = :ID, time_col = :t, evid_col = :EVID)
    @test get_individual(dm_ev, 2).re_groups.η_year == [2020, 2022]
    @test get_re_indices(dm_ev, 2; obs_only = false).η_year == [1, 3]
    @test NoLimits.laplace_marginal(dm_ev, θ) ≈ NoLimits.laplace_marginal(dm, θ)

    # A Union{Missing, Float64} time column without missing values is accepted and
    # stored as Float64 (F28).
    dm_m = DataModel(model, allowmissing(df, :t); primary_id = :ID, time_col = :t)
    @test eltype(NoLimits.get_df(dm_m).t) === Float64
end

@testset "DataModel rejects year varying within individuals for ODE models" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + η_id + η_year
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        YEAR = [2020, 2021, 2021, 2020, 2022],
        t = [0.0, 0.5, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 1.2, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df; primary_id = :ID, time_col = :t)
end

@testset "DataModel allows year varying within individuals for continuous-time HMM models" begin
    model = @Model begin
        @fixedEffects begin
            λ12_r = RealNumber(0.1, scale = :log)
            λ21_r = RealNumber(0.1, scale = :log)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
            dt = Covariate()
        end

        @randomEffects begin
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @formulas begin
            λ12 = exp(λ12_r + η_year)
            λ21 = exp(λ21_r)
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
            Q = [-λ12 λ12; λ21 -λ21]
            y ~ ContinuousTimeDiscreteStatesHMM(
                Q,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4]),
                dt
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        YEAR = [2020, 2021, 2021, 2020, 2022],
        t = [0.0, 1.0, 2.0, 0.0, 1.0],
        dt = [1.0, 1.0, 1.0, 1.0, 1.0],
        y = [0, 1, 1, 1, 0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test dm isa DataModel
end

@testset "DataModel allows year varying within individuals for discrete-time HMM models" begin
    model = @Model begin
        @fixedEffects begin
            p11_r = RealNumber(0.0)
            p22_r = RealNumber(0.0)
            p1_r = RealNumber(0.0)
            p2_r = RealNumber(0.0)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @formulas begin
            p11 = 1 / (1 + exp(-(p11_r + η_year)))
            p22 = 1 / (1 + exp(-p22_r))
            p1 = 1 / (1 + exp(-p1_r))
            p2 = 1 / (1 + exp(-p2_r))
            P = [p11 (1 - p11); (1 - p22) p22]
            y ~ DiscreteTimeDiscreteStatesHMM(
                P,
                (Bernoulli(p1), Bernoulli(p2)),
                Categorical([0.6, 0.4])
            )
        end
    end

    df = DataFrame(
        ID = [1, 1, 1, 2, 2],
        YEAR = [2020, 2021, 2021, 2020, 2022],
        t = [0.0, 1.0, 2.0, 0.0, 1.0],
        y = [0, 1, 1, 1, 0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test dm isa DataModel
end

# Shared by the two c_year-inconsistency testsets below.
const dm_model_cyear_re = @Model begin
    @fixedEffects begin
        σ = RealNumber(0.5)
    end

    @covariates begin
        t = Covariate()
        c_year = ConstantCovariate(; constant_on = :YEAR)
    end

    @randomEffects begin
        η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
        η_year = RandomEffect(Normal(c_year, 1.0); column = :YEAR)
    end

    @formulas begin
        y ~ Normal(η_id + η_year, σ)
    end
end

@testset "DataModel errors when year covariate varies within YEAR group" begin
    model = dm_model_cyear_re

    # YEAR=2020 appears with two different c_year values.
    df_bad = DataFrame(
        ID = [1, 1, 2, 2],
        YEAR = [2020, 2020, 2020, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        c_year = [2.0, 2.5, 2.0, 3.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)
end

@testset "DataModel errors when constant covariate varies within primary_id" begin
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c_year = ConstantCovariate(; constant_on = :YEAR)
        end

        @randomEffects begin
            η_year = RandomEffect(Normal(c_year, 1.0); column = :YEAR)
        end

        @formulas begin
            y ~ Normal(η_year, σ)
        end
    end

    # c_year is constant within YEAR groups, but varies within ID=1.
    df_bad = DataFrame(
        ID = [1, 1, 2, 2],
        YEAR = [2020, 2021, 2020, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        c_year = [0.1, 0.2, 0.1, 0.2],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)

    # 0.0 and -0.0 are the same covariate value within a YEAR group (#543).
    df_zero = DataFrame(
        ID = [1, 1, 2, 2],
        YEAR = [2020, 2020, 2020, 2020],
        t = [0.0, 1.0, 0.0, 1.0],
        c_year = [0.0, 0.0, -0.0, -0.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )
    @test DataModel(model, df_zero; primary_id = :ID, time_col = :t) isa DataModel
end

@testset "DataModel errors when individual spans years and YEAR covariate is inconsistent" begin
    model = dm_model_cyear_re

    # ID=1 spans 2020 and 2021; YEAR=2020 has inconsistent c_year.
    df_bad = DataFrame(
        ID = [1, 1, 1, 2],
        YEAR = [2020, 2020, 2021, 2021],
        t = [0.0, 1.0, 2.0, 0.0],
        c_year = [2.0, 2.5, 3.0, 3.0],
        y = [1.0, 1.1, 1.2, 0.9]
    )

    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)
end

@testset "DataModel errors when constant covariate varies within primary_id" begin
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c_id = ConstantCovariate(; constant_on = :ID)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(c_id, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(η_id, σ)
        end
    end

    df_bad = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        c_id = [1.0, 2.0, 3.0, 3.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    err = try
        DataModel(model, df_bad; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    # The message names the differing values and rows (#543).
    @test occursin("c_id: 1.0 (row 1) vs 2.0 (row 2)", err.msg)

    df_zero = copy(df_bad)
    df_zero.c_id = [0.0, -0.0, 3.0, 3.0]
    @test DataModel(model, df_zero; primary_id = :ID, time_col = :t) isa DataModel
end

@testset "DataModel rejects time-varying REs in preDE" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_year = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end

        @preDifferentialEquation begin
            pre = a + η_year
        end

        @formulas begin
            y ~ Normal(pre + η_id, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        YEAR = [2020, 2021, 2020, 2021],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df; primary_id = :ID, time_col = :t)
end

@testset "DataModel preDE with multiple RE groups (valid)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            c_id = ConstantCovariate(; constant_on = :ID)
            c_year = ConstantCovariate(; constant_on = :YEAR)
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(c_id, 1.0); column = :ID)
            η_year = RandomEffect(Normal(c_year, 1.0); column = :YEAR)
        end

        @preDifferentialEquation begin
            pre = a + η_id
        end

        @formulas begin
            y ~ Normal(pre + η_year, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 2],
        YEAR = [2020, 2020, 2021, 2021, 2021],
        t = [0.0, 1.0, 0.0, 1.0, 2.0],
        c_id = [1.0, 1.0, 2.0, 2.0, 2.0],
        c_year = [0.1, 0.1, 0.2, 0.2, 0.2],
        y = [1.0, 1.1, 0.9, 1.0, 1.05]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ind1 = get_individual(dm, 1)
    re_idxs = get_re_indices(dm, ind1)
    @test length(unique(re_idxs.η_year)) == 1
end

@testset "DataModel RE constant covariate vector validation" begin
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            x = ConstantCovariateVector([:Age, :Weight])
        end

        @randomEffects begin
            η = RandomEffect(Normal(x.Age + x.Weight, 1.0); column = :SITE)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    df_bad = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        Age = [10.0, 11.0, 20.0, 20.0],
        Weight = [50.0, 50.0, 60.0, 60.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df_bad; primary_id = :ID, time_col = :t)

    # A fixed effect named like a synthesized flat name (x_1) is not a covariate.
    model_flat = @Model begin
        @fixedEffects begin
            x_1 = RealNumber(1.0)
            σ = RealNumber(0.5; scale = :log)
        end
        @covariates begin
            t = Covariate()
            x = CovariateVector([:z1, :z2])
        end
        @randomEffects begin
            η = RandomEffect(Normal(x_1, 0.3); column = :ID)
        end
        @formulas begin
            y ~ Normal(η + 0.1 * x.z1 - 0.2 * x.z2, σ)
        end
    end
    F = Union{Missing, Float64}
    df_flat = DataFrame(
        ID = [1, 1, 2, 2], t = [0.0, 1.0, 0.0, 1.0],
        z1 = F[0.1, 0.2, 0.3, 0.4], z2 = [1.0, 2.0, 3.0, 4.0], y = [1.0, 1.1, 0.9, 1.2]
    )
    dm_flat = DataModel(model_flat, df_flat; primary_id = :ID, time_col = :t)
    @test get_re_covariate_usage(dm_flat).η == Symbol[]
    # A missing-free Union column is stored narrowed.
    @test eltype(get_individual(dm_flat, 1).series.vary.x.z1) === Float64
end

@testset "DataModel RE validation ignores varying covariates" begin
    model = @Model begin
        @fixedEffects begin
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(z, 1.0); column = :SITE)
        end

        @formulas begin
            y ~ Normal(η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        z = [1.0, 2.0, 3.0, 4.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df; primary_id = :ID, time_col = :t)
end

# Shared by the invalid and valid used-covariates testsets below.
const dm_model_used_cov = @Model begin
    @fixedEffects begin
        σ = RealNumber(0.5)
    end

    @covariates begin
        t = Covariate()
        c1 = ConstantCovariate()
        c2 = ConstantCovariate()
    end

    @randomEffects begin
        η = RandomEffect(Normal(c1, 1.0); column = :SITE)
    end

    @formulas begin
        y ~ Normal(η, σ)
    end
end

@testset "DataModel RE validation only checks used covariates" begin
    model = dm_model_used_cov

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        c1 = [10.0, 10.0, 20.0, 20.0],
        c2 = [1.0, 2.0, 3.0, 4.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    @test_throws ErrorException DataModel(model, df; primary_id = :ID, time_col = :t)

    # Missings are validated by declaration, so a covariate used only in the RE
    # distribution is caught at construction (#309.5).
    df_missing_c1 = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        c1 = [10.0, 10.0, missing, missing],
        c2 = [1.0, 1.0, 3.0, 3.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )
    @test_throws r"missing on every row of ID 2.*Leave out these individuals or impute" DataModel(
        model, df_missing_c1; primary_id = :ID, time_col = :t
    )
end

@testset "Covariates are validated on the rows that use them (#536)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            s = RealNumber(0.4; scale = :log)
        end
        @covariates begin
            t = Covariate()
            z = Covariate()
            wt = ConstantCovariate(; constant_on = [:ID, :SITE])
        end
        @formulas begin
            y ~ Normal(a + 0.1 * z + 0.01 * wt, s)
        end
    end
    F = Union{Missing, Float64}
    ref = DataFrame(
        ID = [1, 1, 1, 2, 2, 2], SITE = [1, 1, 1, 2, 2, 2], t = [0.0, 0.5, 1.0, 0.0, 1.0, 2.0],
        EVID = [1, 0, 0, 0, 0, 1],
        AMT = zeros(6), RATE = zeros(6), CMT = ones(Int, 6),
        z = F[1.0, 2.0, 0.5, 1.5, 0.7, 1.1], wt = F[70, 70, 70, 55, 55, 55],
        y = F[missing, 0.1, -0.2, 0.3, 0.0, missing]
    )
    mk(d) = DataModel(model, d; primary_id = :ID, time_col = :t, evid_col = :EVID)
    ll(dm) = complete_data_loglikelihood(dm, NoLimits.get_params(dm; scale = :untransformed))
    ll_ref = ll(mk(ref))
    evt = findall(!=(0), ref.EVID)

    # Varying covariates: missing and non-finite cells on event rows are both unused.
    d = copy(ref); d.z[evt] .= NaN
    @test ll(mk(d)) == ll_ref
    d = copy(ref); d.z[evt] .= missing
    dm = mk(d)
    @test ll(dm) == ll_ref
    @test eltype(get_individual(dm, 1).series.vary.z) === Float64
    d = copy(ref); d.z[2] = NaN
    @test_throws "non-finite value NaN in row 2" mk(d)

    # Non-finite AMT/RATE name the row of the frame.
    d = copy(ref); d.AMT[evt[end]] = NaN
    @test_throws "non-finite value NaN in row $(evt[end])" mk(d)
    d = copy(ref); d.RATE[evt[end]] = Inf
    @test_throws "non-finite value Inf in row $(evt[end])" mk(d)

    # Constant covariates: read from the individual's non-missing rows.
    d = copy(ref); d.wt[evt] .= missing
    dm = mk(d)
    @test ll(dm) == ll_ref
    @test [NoLimits.get_const_cov(ind).wt for ind in NoLimits.get_individuals(dm)] == [70.0, 55.0]
    @test only(filter(r -> r.name == Symbol("wt.wt"), summarize(dm).covariate_stats)).stats.mean == 62.5
    d = copy(ref); d.wt[evt] .= 999.0
    @test_throws "varies within primary_id" mk(d)
    d = copy(ref); d.wt[4:6] .= missing
    @test_throws "missing on every row of ID 2" mk(d)

    # A constant_on column absent from the data names the covariate (#536).
    err = try
        mk(select(ref, Not(:SITE)))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Constant covariate wt", err.msg) && occursin("constant_on = :SITE", err.msg)
end

@testset "DataModel RE validation only checks used covariates (valid)" begin
    model = dm_model_used_cov

    df_ok = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        c1 = [10.0, 10.0, 20.0, 20.0],
        c2 = [1.0, 1.0, 3.0, 3.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df_ok; primary_id = :ID, time_col = :t)
    @test length(get_individuals(dm)) == 2
end

@testset "DataModel primary_id inference" begin
    dm = DataModel(dm_model_lin_eta, dm_df_two_rows; time_col = :t)
    @test get_primary_id(dm) == :ID

    model_multi = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η1 = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η2 = RandomEffect(Normal(0.0, 1.0); column = :YEAR)
        end
        @formulas begin
            lin = a + η1 + η2
            y ~ Normal(lin, σ)
        end
    end

    df2 = DataFrame(
        ID = [1, 1],
        YEAR = [2020, 2020],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )
    @test_throws ErrorException DataModel(model_multi, df2; time_col = :t)
end

@testset "DataModel includes t for ODE models" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ind1 = get_individual(dm, 1)
    @test ind1.series.vary.t == [0.0, 1.0]
end

@testset "DataModel saveat policy" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t) + x1(t + 0.25), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 0.5, 1.0],
        EVID = [1, 0, 0],
        AMT = [100.0, 0.0, 0.0],
        RATE = [0.0, 0.0, 0.0],
        CMT = [1, 1, 1],
        y = [missing, 1.1, 1.2]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t, evid_col = :EVID)
    ind1 = get_individual(dm, 1)
    @test ind1.saveat == [0.0, 0.5, 0.75, 1.0, 1.25]

    model_dense = set_solver_config(model; saveat_mode = :dense)
    dm_dense = DataModel(model_dense, df; primary_id = :ID, time_col = :t, evid_col = :EVID)
    ind1_dense = get_individual(dm_dense, 1)
    @test ind1_dense.saveat === nothing
end

@testset "DataModel saveat with time offsets" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t) + x1(t + 0.25) + x1(t + (1 / 4)), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    dm = DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
    ind1 = get_individual(dm, 1)
    @test ind1.saveat == [0.0, 0.25, 1.0, 1.25]
    @test ind1.tspan == (0.0, 1.25)

    model_dense = set_solver_config(model; saveat_mode = :dense)
    dm_dense = DataModel(model_dense, df; primary_id = :ID, time_col = :t)
    ind1_dense = get_individual(dm_dense, 1)
    @test ind1_dense.tspan == (0.0, 1.25)

    # An offset that is not `t +- literal` is named as such under :saveat.
    model_expr = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end
        @initialDE begin
            x1 = 1.0
        end
        @formulas begin
            y ~ Normal(x1(t + 2 * 0.125), σ)
        end
    end
    @test_throws "time offsets that are not" DataModel(
        set_solver_config(model_expr; saveat_mode = :saveat), df; primary_id = :ID, time_col = :t
    )
end

@testset "DataModel errors on negative time offsets" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t - 0.5), σ)
        end
    end

    df = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        y = [1.0, 1.1]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    @test_throws ErrorException DataModel(model_saveat, df; primary_id = :ID, time_col = :t)

    # The guard compares against the actual integration start, not the literal t=0
    # (#287): a lag below the individual's first time still errors at negative times.
    df_neg = DataFrame(ID = [1, 1], t = [-6.0, -4.0], y = [1.0, 1.1])
    @test_throws ErrorException DataModel(
        model_saveat, df_neg; primary_id = :ID, time_col = :t, t0 = nothing
    )
    # ... while an explicit t0 below the lagged time makes the same model valid.
    dm_ok = DataModel(
        model_saveat, df_neg; primary_id = :ID, time_col = :t, t0 = -10.0
    )
    @test get_individual(dm_ok, 1).tspan[1] == -10.0

    # Only observation rows are checked: a dose at t0 needs no earlier time (F20).
    df_dose = DataFrame(
        ID = 1, t = [0.0, 0.5, 1.0], EVID = [1, 0, 0], AMT = [1.0, 0.0, 0.0],
        RATE = 0.0, CMT = 1, y = [missing, 1.0, 1.1]
    )
    dm_dose = DataModel(model_saveat, df_dose; primary_id = :ID, time_col = :t, evid_col = :EVID)
    @test get_individual(dm_dose, 1).tspan == (0.0, 0.5)

    # Rows where the outcome is missing are not checked (#512): there the lagged time is
    # clamped into the span, and the clamped time is a saved point.
    df_miss = DataFrame(ID = 1, t = [0.0, 1.0, 2.0], y = [missing, 1.1, 0.9])
    ind_miss = get_individual(DataModel(model_saveat, df_miss; primary_id = :ID, time_col = :t), 1)
    @test ind_miss.tspan == (0.0, 1.5)
    @test ind_miss.saveat == [0.0, 0.5, 1.5]

    # Per outcome (#512): x(t - 1) feeds only y2, which is missing at t = 0 and 1. The
    # covariate time x(t + 2dt) extends the span on observed rows (#533) and is clamped
    # into it where y1 is missing (t = 2, x(12)).
    model2 = @Model begin
        @fixedEffects begin
            k = RealNumber(0.3; scale = :log)
            σ = RealNumber(0.2; scale = :log)
        end
        @covariates begin
            t = Covariate()
            dt = Covariate()
        end
        @DifferentialEquation begin
            D(x) ~ -k * x
        end
        @initialDE begin
            x = 1.0
        end
        @formulas begin
            y1 ~ Normal(x(t + 2 * dt), σ)
            y2 ~ Normal(x(t - 1.0), σ)
        end
    end
    m2 = set_solver_config(model2; closed_form = :off, kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10))
    df2 = DataFrame(
        ID = 1, t = [0.0, 1.0, 2.0, 3.0], dt = [0.0, 0.0, 5.0, 1.0],
        y1 = Union{Missing, Float64}[1.02, 0.7, missing, 0.25],
        y2 = Union{Missing, Float64}[missing, missing, 0.78, 0.52]
    )
    dm2 = DataModel(m2, df2; primary_id = :ID, time_col = :t)
    @test get_individual(dm2, 1).tspan == (0.0, 5.0)
    θ2 = NoLimits.get_params(dm2; scale = :untransformed)
    ll2(v) = NoLimits.loglikelihood(dm2, ComponentArray(v, getaxes(θ2)), ComponentArray())
    ll2_an(v) = logpdf(Normal(1.0, v[2]), 1.02) + logpdf(Normal(exp(-v[1]), v[2]), 0.7) +
        logpdf(Normal(exp(-5v[1]), v[2]), 0.25) + logpdf(Normal(exp(-v[1]), v[2]), 0.78) +
        logpdf(Normal(exp(-2v[1]), v[2]), 0.52)
    @test ll2(collect(θ2)) ≈ ll2_an(collect(θ2)) rtol = 1.0e-7
    @test ForwardDiff.gradient(ll2, collect(θ2)) ≈ ForwardDiff.gradient(ll2_an, collect(θ2)) rtol = 1.0e-5
    # Output paths solve up to such a time instead of clamping it (#567): simulate_data and
    # get_residuals report x(12) on the missing y1 row on both ODE paths. Before the start
    # (y2 at t = 0) the clamp to x(0) stays (#512).
    k2 = θ2.k
    for cf in (:off, :auto)
        mc = set_solver_config(model2; closed_form = cf, kwargs = (; abstol = 1.0e-10, reltol = 1.0e-10))
        dmc = DataModel(mc, df2; primary_id = :ID, time_col = :t)
        sim2 = simulate_data(dmc; replace_missings = true, noise = false)
        @test sim2.y1[3] ≈ exp(-12k2) rtol = 1.0e-6
        @test sim2.y2[1:2] ≈ [1.0, 1.0] rtol = 1.0e-8
        r2 = get_residuals(dmc; residuals = [:raw])
        @test only(r2.fitted[(r2.observable .== :y1) .& (r2.time .== 2.0)]) ≈ exp(-12k2) rtol = 1.0e-6
        # An infusion (rate 0.5 on [0.5, 4.5]) that stops after the span end: x(9) on the
        # missing y1 row includes the stop on both paths.
        df3 = DataFrame(
            ID = 1, t = [0.5, 1.0, 2.0, 3.0], dt = [0.0, 0.0, 0.0, 3.0], EVID = [1, 0, 0, 0],
            AMT = [2.0, 0.0, 0.0, 0.0], RATE = [0.5, 0.0, 0.0, 0.0], CMT = 1,
            y1 = Union{Missing, Float64}[missing, 1.1, 1.3, missing],
            y2 = Vector{Union{Missing, Float64}}(missing, 4)
        )
        dm3 = @test_logs (:warn, r"truncat") match_mode = :any DataModel(
            mc, df3; primary_id = :ID, time_col = :t, evid_col = :EVID, amt_col = :AMT,
            rate_col = :RATE, cmt_col = :CMT
        )
        @test last(get_individual(dm3, 1).tspan) < 4.5
        x9 = exp(-9k2) + 0.5 / k2 * (1 - exp(-4k2)) * exp(-4.5k2)
        @test simulate_data(dm3; replace_missings = true, noise = false).y1[4] ≈ x9 rtol = 1.0e-6
    end
    # Covariate formula times inside the span are stops of the dense likelihood solve, like
    # the observation times and the constant offsets: states are read at saved points (#568).
    df2c = DataFrame(
        ID = 1, t = [0.0, 1.0, 2.0, 3.0], dt = [0.15, 0.2, 0.0, 0.0],
        y1 = [1.0, 0.7, 0.5, 0.4], y2 = Union{Missing, Float64}[missing, missing, 0.78, 0.52]
    )
    dm2c = DataModel(m2, df2c; primary_id = :ID, time_col = :t)
    @test NoLimits.build_ll_cache(dm2c).dense_tstops[1] == [0.0 + 2 * 0.15, 1.0, 1.0 + 2 * 0.2, 2.0, 3.0]
    # y2 observed at t = 0.5 needs x(-0.5): still rejected, naming the outcome.
    df2_bad = DataFrame(
        ID = 1, t = [0.5, 1.0], dt = 0.0,
        y1 = Union{Missing, Float64}[missing, 0.7], y2 = Union{Missing, Float64}[0.9, missing]
    )
    err2 = try
        DataModel(m2, df2_bad; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err2 isa ErrorException
    @test occursin("outcome y2", err2.msg)
end

@testset "DataModel errors on offsets below dynamic covariate support" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(0.1)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            w1 = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @DifferentialEquation begin
            D(x1) ~ -a * x1 + w1(t)
        end

        @initialDE begin
            x1 = 1.0
        end

        @formulas begin
            y ~ Normal(x1(t - 0.5) + x1(t + 0.5), σ)
        end
    end

    # rows start at t = 0.5, so t_first + offset = 0.0 clears the negative-time check,
    # but the interpolants have no support below 0.5.
    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.5, 1.0, 2.0],
        w1 = [1.0, 1.2, 1.4],
        y = [1.0, 1.1, 1.2]
    )

    model_saveat = set_solver_config(model; saveat_mode = :saveat)
    err = try
        DataModel(model_saveat, df; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err isa ErrorException
    @test occursin("dynamic covariate support", err.msg)
    @test occursin("-0.5", err.msg)
    @test occursin("[0.5, 2.0]", err.msg)

    # The mirrored upper-bound guard: the +0.5 offset pushes the integration past the
    # covariate support, which used to escape as a raw extrapolation error (#309).
    df_up = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        w1 = [1.0, 1.2, 1.4],
        y = [1.0, 1.1, 1.2]
    )
    err_up = try
        DataModel(model_saveat, df_up; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err_up isa ErrorException
    @test occursin("later than the dynamic covariate support", err_up.msg)
    @test occursin("2.5", err_up.msg)
    # Output paths do not solve this DE past the covariate support for x1(t + 0.5) (#567).
    @test !NoLimits._needs_offset_probe(model)

    # Shifted dynamic-covariate calls in @formulas are checked against the support too,
    # per outcome on the rows where it is observed (#567).
    shift_model = @Model begin
        @fixedEffects begin
            c = RealNumber(1.5)
            σ = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
            w1 = DynamicCovariate(; interpolation = LinearInterpolation)
        end
        @formulas begin
            y ~ Normal(c + w1(t - 1.0), σ)
            z ~ Normal(c + w1(t), σ)
        end
    end
    df_shift = DataFrame(
        ID = 1, t = [0.0, 1.0, 2.0], w1 = [1.0, 1.2, 1.4],
        y = Union{Missing, Float64}[1.0, 1.1, 1.2], z = [2.4, 2.6, 2.9]
    )
    err_shift = try
        DataModel(shift_model, df_shift; primary_id = :ID, time_col = :t)
        nothing
    catch e
        e
    end
    @test err_shift isa ErrorException
    @test occursin("w1 at shifted times outside their support", err_shift.msg)
    @test occursin("outcome y", err_shift.msg)
    @test occursin("[0.0, 2.0]", err_shift.msg)
    # Where y is missing (t = 0) the shifted time is clamped into the support: w1(0).
    df_shift.y[1] = missing
    dm_shift = DataModel(shift_model, df_shift; primary_id = :ID, time_col = :t)
    θs = NoLimits.get_params(dm_shift; scale = :untransformed)
    ref_shift = logpdf(Normal(2.5, 0.5), 1.1) + logpdf(Normal(2.7, 0.5), 1.2) +
        sum(logpdf.(Normal.([2.5, 2.7, 2.9], 0.5), df_shift.z))
    @test NoLimits.complete_data_loglikelihood(dm_shift, θs) ≈ ref_shift rtol = 1.0e-12
    @test simulate_data(dm_shift; replace_missings = true, noise = false).y[1] ≈ 2.5

    # A guarded shifted call need not run on every row, so it is not rejected.
    guard_model = @Model begin
        @fixedEffects begin
            c = RealNumber(1.5)
            σ = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
            w1 = DynamicCovariate(; interpolation = LinearInterpolation)
        end
        @formulas begin
            y ~ Normal(c + (t >= 1.0 ? w1(t - 1.0) : w1(t)), σ)
        end
    end
    dm_guard = DataModel(guard_model, df_up; primary_id = :ID, time_col = :t)
    θg = NoLimits.get_params(dm_guard; scale = :untransformed)
    ref_guard = sum(logpdf.(Normal.([2.5, 2.5, 2.7], 0.5), df_up.y))
    @test NoLimits.complete_data_loglikelihood(dm_guard, θg) ≈ ref_guard rtol = 1.0e-12
end

@testset "DataModel pairing creates multiple batches" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η_id = RandomEffect(Normal(0.0, 1.0); column = :ID)
            η_site = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @formulas begin
            lin = a + η_id + η_site
            y ~ Normal(lin, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2, 3, 3, 4, 4],
        SITE = [:A, :A, :A, :A, :B, :B, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0, 1.2, 1.1, 1.0, 0.95]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    batches = get_batches(dm)
    @test length(batches) == 2
    @test all(length.(batches) .== 2)
    # get_batch_ids indexes get_batches, also for the estimation pairing.
    in_own_batch(ids, bs) = all(i -> checkbounds(Bool, bs, ids[i]) && i in bs[ids[i]], eachindex(ids))
    @test in_own_batch(get_batch_ids(dm), batches)
    pairing, _, _ = NoLimits._build_re_batch_infos(dm, NamedTuple())
    @test in_own_batch(pairing.batch_ids, pairing.batches)
end

@testset "DataModel dynamic covariates" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            w1 = DynamicCovariate(; interpolation = LinearInterpolation)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            lin = a + w1(t) + η
            y ~ Normal(lin, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 0.5, 1.0],
        w1 = [1.0, 1.2, 1.4],
        y = [1.0, 1.1, 1.2]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ind1 = get_individual(dm, 1)
    @test ind1.series.dyn.w1(0.25) ≈ 1.1
end

@testset "DataModel primary_id validation" begin
    @test_throws ErrorException DataModel(
        dm_model_lin_eta, dm_df_two_rows; primary_id = :SUBJ, time_col = :t
    )
end

@testset "DataModel informs for numeric random-effect ids" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    empty!(NoLimits._warned_numeric_re_group_cols)
    dm = nothing
    @test_logs (:info, r"numeric random-effect grouping levels") begin
        dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    end
    @test dm isa DataModel
end

@testset "DataModel warns for weakly identified random effects" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :OBS)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        OBS = [1, 2, 3],
        t = [0.0, 1.0, 2.0],
        y = [1.0, 1.1, 1.2]
    )

    dm = nothing
    @test_logs (:info, r"numeric random-effect grouping levels") (
        :warn, r"weakly identified",
    ) begin
        dm = DataModel(model, df; primary_id = :OBS, time_col = :t)
    end
    @test dm isa DataModel
end

@testset "DataModel allows identifiable random effects" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end

        @formulas begin
            y ~ Normal(a + η, σ)
        end
    end

    df = DataFrame(
        ID = [1, 1, 2, 2],
        SITE = [:A, :A, :B, :B],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [1.0, 1.1, 0.9, 1.0]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test length(get_individuals(dm)) == 2
end

@testset "DataModel infers obs_cols from formulas" begin
    dm = DataModel(dm_model_lin_eta, dm_df_two_rows; primary_id = :ID, time_col = :t)
    ind1 = get_individual(dm, 1)
    @test ind1.series.obs.y == [1.0, 1.1]
end

@testset "DataModel supports mixed-type primary_id values" begin
    model = dm_model_no_re

    df = DataFrame(
        ID = Any[1, 1, "2", "2"],
        t = [0.0, 1.0, 0.0, 1.0],
        y = [0.1, 0.2, 0.0, -0.1]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    @test length(get_individuals(dm)) == 2
    @test get_individual(dm, 1).series.obs.y == [0.1, 0.2]
    @test get_individual(dm, "2").series.obs.y == [0.0, -0.1]

    # Column keywords also accept the string spelling (#255).
    dm_str = DataModel(model, df; primary_id = "ID", time_col = "t")
    @test get_primary_id(dm_str) === get_primary_id(dm)
    @test get_time_col(dm_str) === get_time_col(dm)
    @test length(get_individuals(dm_str)) == length(get_individuals(dm))
end

@testset "DataModel validates missing covariates by declaration" begin
    model_used = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @formulas begin
            y ~ Normal(a + z, σ)
        end
    end

    df_used_missing = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        z = [0.1, missing],
        y = [0.1, 0.2]
    )
    @test_throws ErrorException DataModel(
        model_used, df_used_missing; primary_id = :ID, time_col = :t
    )
    @test_throws "first at row 2" DataModel(
        model_used, df_used_missing; primary_id = :ID, time_col = :t
    )
    # Without random effects there is no grouping column to infer primary_id from (F42).
    @test_throws "without random effects" DataModel(
        model_used, dropmissing(df_used_missing); time_col = :t
    )

    model_unused = @Model begin
        @fixedEffects begin
            a = RealNumber(0.2)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            z = Covariate()
        end

        @formulas begin
            y ~ Normal(a, σ)
        end
    end

    df_unused_missing = DataFrame(
        ID = [1, 1],
        t = [0.0, 1.0],
        z = [0.1, missing],
        y = [0.1, 0.2]
    )

    # Declared but unused covariates are validated too: their missings otherwise only
    # surfaced later, inside a distribution or the DE (#309.5, #315).
    @test_throws "contains missing values" DataModel(
        model_unused, df_unused_missing; primary_id = :ID, time_col = :t
    )
end

@testset "DataModel allows partially missing observables on observation rows (regression)" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σy = RealNumber(0.4)
            σz = RealNumber(0.6)
        end

        @covariates begin
            t = Covariate()
        end

        @formulas begin
            μ = a + 0.1 * t
            y ~ Normal(μ, σy)
            z ~ Normal(μ + 1.0, σz)
        end
    end

    df = DataFrame(
        ID = [1, 1, 1],
        t = [0.0, 1.0, 2.0],
        y = Union{Missing, Float64}[1.0, missing, 1.2],
        z = Union{Missing, Float64}[2.1, 2.0, missing]
    )

    dm = DataModel(model, df; primary_id = :ID, time_col = :t)
    ind = get_individual(dm, 1)
    @test isequal(ind.series.obs.y, Union{Missing, Float64}[1.0, missing, 1.2])
    @test isequal(ind.series.obs.z, Union{Missing, Float64}[2.1, 2.0, missing])
end

# Subjects that differ in dose events get different concrete `Individual` types. `map`
# would widen those to the typejoin `Individual{...} where CB`, which is abstract and
# dispatches dynamically on every field access; a Union is union-split instead.
@testset "individuals eltype stays union-split with mixed dosing" begin
    model = @Model begin
        @fixedEffects begin
            ke = RealNumber(0.5, scale = :log)
            σ = RealNumber(0.3, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :ID)
        end
        @DifferentialEquation begin
            D(A) ~ -ke * exp(η) * A
        end
        @initialDE begin
            A = 0.0
        end
        @formulas begin
            y ~ Normal(A(t), σ)
        end
    end
    # ID 1 and 2 are dosed; ID 3 never is, so its callbacks differ in type.
    df = DataFrame(
        ID = [1, 1, 1, 2, 2, 2, 3, 3],
        t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 1.0, 2.0],
        EVID = [1, 0, 0, 1, 0, 0, 0, 0],
        AMT = [10.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],
        RATE = zeros(8),
        CMT = ones(Int, 8),
        y = Union{Missing, Float64}[missing, 1.0, 0.8, missing, 0.6, 0.4, 0.2, 0.1]
    )
    dm = DataModel(
        model, df; primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    inds = get_individuals(dm)
    E = eltype(inds)
    @test length(unique(map(typeof, inds))) > 1      # the case actually arose
    @test !isa(E, UnionAll)                          # not widened to the typejoin
    @test isa(E, Union)
    # Homogeneous data must still land on a single concrete type (Union{T} === T).
    dm1 = DataModel(
        model, df[df.ID .<= 2, :]; primary_id = :ID, time_col = :t,
        evid_col = :EVID, amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
    @test isconcretetype(eltype(get_individuals(dm1)))

    # AMT=0 with RATE!=0 is a zero-duration infusion the two solve paths disagree on (#308).
    df_zero_amt = copy(df)
    df_zero_amt.AMT[1] = 0.0
    df_zero_amt.RATE[1] = 5.0
    @test_throws ErrorException DataModel(
        model, df_zero_amt; primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )

    # With a DE, an individual with only event rows has no observation time to solve
    # from -- rejected instead of a BoundsError during the solve (#308).
    df_dosing_only = copy(df)
    df_dosing_only.EVID[7:8] .= 1
    @test_throws ErrorException DataModel(
        model, df_dosing_only; primary_id = :ID, time_col = :t, evid_col = :EVID,
        amt_col = :AMT, rate_col = :RATE, cmt_col = :CMT
    )
end

@testset "chunked (ChainedVector) columns from CSV" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            σ = RealNumber(0.5)
        end

        @covariates begin
            t = Covariate()
            w = ConstantCovariate(; constant_on = :id)
        end

        @randomEffects begin
            η = RandomEffect(Normal(0.0, 1.0); column = :id)
        end

        @formulas begin
            y ~ Normal(a + w + η, σ)
        end
    end

    cols = (
        id = [["a", "a"], ["b", "b"]], t = [[0.0, 1.0], [0.0, 1.0]],
        w = [[1.0, 1.0], [2.0, 2.0]], y = [[1.0, 1.1], [0.9, 1.0]],
    )
    df_chained = DataFrame(map(ChainedVector, cols); copycols = false)
    df_plain = DataFrame(map(c -> reduce(vcat, c), cols))
    @test df_chained.id isa ChainedVector

    dm_chained = DataModel(model, df_chained; primary_id = :id, time_col = :t)
    dm_plain = DataModel(model, df_plain; primary_id = :id, time_col = :t)
    inds_plain = get_individuals(dm_plain)
    @test length(get_individuals(dm_chained)) == length(inds_plain)
    for (i, ind) in enumerate(get_individuals(dm_chained))
        @test get_const_cov(ind) == get_const_cov(inds_plain[i])
        @test get_re_groups(ind) == get_re_groups(inds_plain[i])
        @test get_obs(get_series(ind)) == get_obs(get_series(inds_plain[i]))
    end
end

@testset "DataModel data validation" begin
    model = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            s = RealNumber(0.5)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a, s)
        end
    end
    build(df) = DataModel(model, df; primary_id = :ID, time_col = :t)

    @test_throws ErrorException build(DataFrame(ID = Int[], t = Float64[], y = Float64[]))
    @test_throws ErrorException build(
        DataFrame(
            ID = [1, 1], t = [0.0, 1.0], y = [1.0, NaN]
        )
    )
    @test_throws ErrorException build(
        DataFrame(
            ID = [1, 1], t = [0.0, Inf], y = [1.0, 1.1]
        )
    )
    @test_throws ErrorException build(
        DataFrame(
            ID = [1, 1], t = ["0", "1"], y = [1.0, 1.1]
        )
    )
    # An all-missing outcome frame is a valid simulation target, so it warns at
    # construction and is refused by fit_model instead.
    dm_missing = @test_logs (:warn,) match_mode = :any build(
        DataFrame(
            ID = [1, 1], t = [0.0, 1.0], y = Union{Missing, Float64}[missing, missing]
        )
    )
    @test_throws ErrorException fit_model(dm_missing, NoLimits.MLE())
    # Duplicate and unsorted timepoints are warnings, not errors.
    @test_logs (:warn,) match_mode = :any build(
        DataFrame(
            ID = [1, 1], t = [0.0, 0.0], y = [1.0, 1.1]
        )
    )
    @test_logs (:warn,) match_mode = :any build(
        DataFrame(
            ID = [1, 1], t = [1.0, 0.0], y = [1.0, 1.1]
        )
    )
    # The listed IDs are the first ones in data order.
    @test_logs (:warn, r"within ID s1, s2, s3, s4, s5\.") match_mode = :any build(
        DataFrame(
            ID = repeat(["s$i" for i in 1:12]; inner = 2), t = repeat([1.0, 0.0], 12),
            y = collect(range(0.5, 1.5; length = 24))
        )
    )

    model_re = @Model begin
        @fixedEffects begin
            a = RealNumber(1.0)
            s = RealNumber(0.5)
        end
        @randomEffects begin
            eta = RandomEffect(Normal(0.0, 1.0); column = :SITE)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ Normal(a + eta, s)
        end
    end
    msg = try
        DataModel(
            model_re, DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [1.0, 1.1]);
            primary_id = :ID, time_col = :t
        )
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("eta", msg) && occursin("SITE", msg)
end

@testset "multivariate observation missingness is validated at construction (#249)" begin
    # Vector-valued outcomes used to be inspected only one level deep, so nested
    # missing/NaN components reached `logpdf` and raised a MethodError mid-fit.
    model = @Model begin
        @fixedEffects begin
            μ = RealVector([0.0, 0.0])
            σ = RealNumber(1.0, scale = :log)
        end
        @covariates begin
            t = Covariate()
        end
        @formulas begin
            y ~ MvNormal(collect(μ), [σ^2 0.5; 0.5 σ^2])
        end
    end
    mk(vals) = DataModel(
        model, DataFrame(ID = [1, 1], t = [0.0, 1.0], y = vals);
        primary_id = :ID, time_col = :t
    )
    # One observed row next to an all-missing one: the column keeps a `Union{Missing,…}`
    # element type, which no multivariate logpdf accepts unless it is narrowed first.
    mixed = Vector{Union{Missing, Float64}}[[0.1, 0.2], [missing, missing]]

    dm = mk(mixed)
    @test NoLimits._has_observations(dm)
    θ = NoLimits.get_θ0_untransformed(NoLimits.get_fixed(model))
    @test isfinite(NoLimits.loglikelihood(dm, θ, [ComponentArray()]))

    # A partially observed cell constructs fine (HMM emissions, products and isotropic or
    # diagonal MvNormals use the observed components, #719); one that reaches a distribution
    # without a marginal for it (this dense MvNormal) fails loudly at evaluation instead of
    # silently returning a non-finite log-likelihood.
    dm_partial = mk(Vector{Union{Missing, Float64}}[[0.1, missing], [0.3, 0.4]])
    # Threaded (the default) wraps it in a Task/CompositeException; serial keeps it bare.
    @test_throws "dense-covariance Gaussian" NoLimits.loglikelihood(
        dm_partial, θ, [ComponentArray()]; serialization = NoLimits.EnsembleSerial()
    )
    @test_throws ErrorException NoLimits.loglikelihood(
        dm_partial, θ, [ComponentArray()]; serialization = NoLimits.EnsembleSerial()
    )
    @test_throws "dense-covariance Gaussian" fit_model(dm_partial, NoLimits.MLE())
    # A nested NaN is a non-finite observation just like a scalar NaN.
    @test_throws ErrorException mk(
        Vector{Union{Missing, Float64}}[[NaN, 0.2], [0.3, 0.4]]
    )
    # All components missing == the whole cell missing: legal, and not an observation.
    all_missing = Vector{Union{Missing, Float64}}[
        [missing, missing], [missing, missing],
    ]
    dm_none = @test_logs (:warn,) match_mode = :any mk(all_missing)
    @test !NoLimits._has_observations(dm_none)
    @test NoLimits._obs_is_missing([missing, missing])
    @test !NoLimits._obs_is_missing([0.1, 0.2])

    # Vector cells are copied: in-place edits of the caller's cells do not reach a DataModel.
    for src in (identity, DataFrames.Tables.columntable)
        df_cells = DataFrame(ID = [1, 1], t = [0.0, 1.0], y = [[0.1, 0.2], [0.3, 0.4]])
        dm_cells = DataModel(model, src(df_cells); primary_id = :ID, time_col = :t)
        df_cells.y[1] .= 99.0
        @test get_df(dm_cells).y[1] == [0.1, 0.2]
        @test get_individual(dm_cells, 1).series.obs.y[1] == [0.1, 0.2]
    end

    # A cell shared between rows is copied once and stays shared (#713).
    imgs = [rand(100, 100) for _ in 1:2]
    df_img = DataFrame(
        ID = repeat(1:2, inner = 5), t = repeat(0.0:4.0, 2),
        y = [rand(2) for _ in 1:10], img = repeat(imgs, inner = 5)
    )
    dm_img = DataModel(model, df_img; primary_id = :ID, time_col = :t)
    cells = get_df(dm_img).img
    @test cells[1] === cells[5] && cells[6] === cells[10]
    @test cells[1] !== imgs[1]
    @test Base.summarysize(dm_img) < 1.2 * sum(sizeof, imgs)
end

@testset "batch and likelihood weights column validation" begin
    mk(d; kw...) = DataModel(fx_re_model(), d; primary_id = :ID, time_col = :t, kw...)
    base = copy(fx_re_df())
    ok = copy(base)
    ok.w = Float64.(ok.ID)
    @test NoLimits.get_weights(mk(ok; weights = :w)) == Float64.(1:6)
    @test NoLimits.get_weights(mk(base)) === nothing
    # Strings are accepted like the other column keywords; zero weights are allowed.
    ok.w[ok.ID .== 2] .= 0.0
    @test NoLimits.get_weights(mk(ok; weights = "w"))[2] == 0.0

    bad(f) = (d = copy(base); d.w = f.(d.ID, eachindex(d.ID)); d)
    @test_throws r"varies within ID 1" mk(bad((id, r) -> id == 1 ? Float64(r) : 1.0); weights = :w)
    @test_throws r"negative weight" mk(bad((id, r) -> id == 3 ? -1.0 : 1.0); weights = :w)
    @test_throws r"non-finite" mk(bad((id, r) -> id == 3 ? NaN : 1.0); weights = :w)
    @test_throws r"no positive weight" mk(bad((id, r) -> 0.0); weights = :w)
    @test_throws r"missing values" mk(bad((id, r) -> id == 2 ? missing : 1.0); weights = :w)
    @test_throws ErrorException mk(base; weights = :nope)

    # Individuals sharing a random-effect level (crossed ID x SITE) form one batch and
    # must carry one weight.
    mg = copy(fx_mg_df())
    mg.w = [id <= 2 ? 1.0 : 2.0 for id in mg.ID]
    @test NoLimits.get_weights(
        DataModel(fx_mg_model(), mg; primary_id = :ID, time_col = :t, weights = :w)
    ) == [1.0, 1.0, 2.0, 2.0]
    mg.w = [id == 1 ? 3.0 : 1.0 for id in mg.ID]
    @test_throws r"differs within a batch" DataModel(
        fx_mg_model(), mg; primary_id = :ID, time_col = :t, weights = :w
    )

    # likelihood_weights: the same checks, but they may differ within a batch (#434).
    dmv = DataModel(fx_mg_model(), mg; primary_id = :ID, time_col = :t, likelihood_weights = :w)
    @test NoLimits.get_likelihood_weights(dmv) == [3.0, 1.0, 1.0, 1.0]
    @test NoLimits.get_weights(dmv) === nothing
    @test NoLimits.get_likelihood_weights(mk(base)) === nothing
    @test_throws r"varies within ID 1" mk(bad((id, r) -> id == 1 ? Float64(r) : 1.0); likelihood_weights = :w)
    @test_throws r"negative weight" mk(bad((id, r) -> id == 3 ? -1.0 : 1.0); likelihood_weights = :w)
    @test_throws r"non-finite" mk(bad((id, r) -> id == 3 ? NaN : 1.0); likelihood_weights = :w)
    @test_throws r"no positive weight" mk(bad((id, r) -> 0.0); likelihood_weights = :w)
    @test_throws r"missing values" mk(bad((id, r) -> id == 2 ? missing : 1.0); likelihood_weights = :w)
    @test_throws ErrorException mk(base; likelihood_weights = :nope)

    # Simulation ignores likelihood weights.
    sim(d) = simulate_data(d; rng = Random.Xoshiro(4))
    @test isequal(sim(mk(ok)), sim(mk(ok; likelihood_weights = :w)))
end

@testset "code that runs for every individual is not interpreted" begin
    for f in (:_build_individual, :_build_re_groups)
        @test parentmodule(only(methods(getfield(NoLimits, f)))) === NoLimits   # not the module of `@once`
    end
end

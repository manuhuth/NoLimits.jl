# Batch runner: executed as a fresh `julia` subprocess by runtests.jl, one per
# batch of test files (passed as ARGS). Running each batch in its own process is
# what keeps memory bounded: every distinct `@Model` in the suite generates
# type-specialized native code that Julia never frees within a process, so a
# single process running all ~97 files accumulates enough compiled code to
# exhaust RAM (→ swap → stall). Exiting between batches releases all of it.
#
# Fixtures are included fresh here (lazy/memoized per process), so each batch
# builds only the canonical models its own files actually touch.
using Test
using Random
using NoLimits

include(joinpath(@__DIR__, "fixtures.jl"))

# Gate skip list: with NL_TEST_GATE=true (set in CI.yml) the top-level testsets
# listed in gate_skip.tsv are not run. Unset, everything runs (local runs and
# the weekly coverage run). The list was sized from per-testset time and line
# coverage: its testsets hold half the suite's time and under 1% of its lines.
const _GATE = get(ENV, "NL_TEST_GATE", "") == "true"
const _GATE_SKIP = let d = Dict{String, Set{String}}()
    for l in eachline(joinpath(@__DIR__, "gate_skip.tsv"))
        (isempty(l) || startswith(l, '#')) && continue
        f, name = split(l, '\t'; limit = 2)
        push!(get!(d, f, Set{String}()), name)
    end
    d
end

function _include_file(f)
    listed = get(_GATE_SKIP, f, Set{String}())
    seen = Set{String}()
    include(joinpath(@__DIR__, f)) do ex
        if Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@testset") &&
                ex.args[3] isa String && ex.args[3] in listed
            push!(seen, ex.args[3])
            _GATE && return nothing
        end
        return ex
    end
    # A renamed or removed testset must not leave a dead entry in the list.
    isempty(listed) || @test isempty(setdiff(listed, seen))
    _GATE && !isempty(seen) && @info "gate: skipped $(length(seen)) listed testsets" file = f
    return nothing
end

# A failing @test inside an inner @testset is recorded (not thrown); the
# outermost @testset throws a TestSetException at the end if anything failed,
# which makes this subprocess exit non-zero so the orchestrator sees it.
# verbose: print per-file times in the summary (shard balancing depends on them)
@testset "batch" verbose = true begin
    for f in ARGS
        # @testset starts from the last seed! state, which is process-random without this;
        # NL_TEST_SEED reruns the suite under another stream
        Random.seed!(parse(Int, get(ENV, "NL_TEST_SEED", "1")))
        @testset "$f" begin
            _include_file(f)
        end
    end
end

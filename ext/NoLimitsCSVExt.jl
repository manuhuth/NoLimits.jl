module NoLimitsCSVExt

# Delimited-file parsing for the bundled example datasets. Only `load_warfarin_from_monolix`
# needs it, so CSV.jl is not part of a default install.

import CSV
using DataFrames: DataFrame
using PrecompileTools: @compile_workload
import NoLimits: _csv_read_tsv

function _csv_read_tsv(path)
    return CSV.read(path, DataFrame; delim = '\t', missingstring = ".")
end

# Methods of the packages below NoLimits make most of the code that CSV stores at its own
# installation invalid; reading a table is stored again here, with those packages loaded.
@compile_workload begin
    mktempdir() do dir
        path = joinpath(dir, "a.csv")
        write(path, "ID,t,y,AMT,SEX\n1,0,.,100,M\n1,1.5,2.5,.,F\n2,2,3.5,.,F\n")
        CSV.read(path, DataFrame)
        CSV.read(path, DataFrame; missingstring = ".")
        CSV.read(path, DataFrame; missingstring = [".", "NA"])
    end
end

end

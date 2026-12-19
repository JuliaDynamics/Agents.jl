using Agents
using CairoMakie
using OSMMakie
using GraphMakie
using Test

@testset "plotting" begin
    # Here's the idea: for each space, we create a minimal model
    # and just call `abmplot`, seeing if it errors or not. If not, tests pass.
    function add_random_agents!(model, n = 5)
        for _ in 1:n
            add_agent!(model)
        end
        return model
    end
    dummy_step!(agent, model) = nothing

    @testset "GridSpace" begin
        model = StandardABM(GridAgent{2}, GridSpace((10, 10)); agent_step! = dummy_step!)
        add_random_agents!(model)
        fig, _ = abmplot(model)
        @test true
    end

    @testset "ContinuousSpace" begin
        @kwdef mutable struct ContiAgent <: AbstractAgent
            id::Int
            pos::SVector{2, Float64}
        end
        model = StandardABM(ContiAgent, ContinuousSpace((10, 10)); agent_step! = dummy_step!)
        add_random_agents!(model)
        fig, _ = abmplot(model)
        @test true
    end

    @testset "GraphSpace" begin
        g = Agents.Graphs.complete_graph(5)
        model = StandardABM(GraphAgent, GraphSpace(g); agent_step! = dummy_step!)
        add_random_agents!(model)
        fig, _ = abmplot(model)
        @test true
    end

    @testset "abmexploration" begin
        grow!(model) = (abmproperties(model)[:n] *= 10)
        model = StandardABM(
            GridAgent{2}, GridSpace((10, 10));
            model_step! = grow!, properties = Dict(:n => 1)
        )
        add_random_agents!(model)
        adata, mdata = [(a -> a.pos[1], sum)], [:n]
        alabels, mlabels = ["x"], ["n"]
        data_axes(fig) = [c for c in fig.content if c isa Axis && c.ylabel[] in ("x", "n")]

        fig, _ = abmexploration(model; adata, mdata, alabels, mlabels)
        @test length(data_axes(fig)) == 2
        @test all(ax -> ax.yscale[] == identity, data_axes(fig))
        @test data_axes(fig)[end].xlabel[] == "time"

        linesaxes = (yscale = log10, xlabel = "days")
        fig, abmobs = abmexploration(model; adata, mdata, alabels, mlabels, linesaxes)
        @test all(ax -> ax.yscale[] == log10 && ax.xlabel[] == "days", data_axes(fig))
        # only the data plots change
        @test count(c -> c isa Axis && c.yscale[] == log10, fig.content) == 2
        step!(abmobs, 2)
        @test abmobs.mdf[].n == [1, 100]
    end

    @testset "OpenStreetMapSpace" begin
        osm = OSM.test_map()
        model = StandardABM(OSMAgent, OpenStreetMapSpace(osm); agent_step! = dummy_step!)
        add_random_agents!(model)
        fig, _ = abmplot(model)
        @test true
    end

end

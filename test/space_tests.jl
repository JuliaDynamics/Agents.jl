# TODO: This test file needs a complete re-write...

@testset "Space" begin
    @testset "Graphs" begin
        model = StandardABM(Agent5, GraphSpace(path_graph(5)), warn_deprecation = false)
        @test Agents.nv(model) == 5
        @test Agents.ne(model) == 4
    end

    @testset "Nearby Agents" begin
        undirected = StandardABM(Agent5, GraphSpace(path_graph(5)), warn_deprecation = false)
        @test nearby_positions(3, undirected) == [2, 4]
        @test nearby_positions(1, undirected) == [2]
        @test nearby_positions(5, undirected) == [4]
        @test sort!(nearby_positions(5, undirected, 2)) == [3, 4]
        @test sort!(nearby_positions(3, undirected, 2)) == [1, 2, 4, 5]
        @test nearby_positions(3, undirected; neighbor_type = :out) ==
            nearby_positions(3, undirected; neighbor_type = :in) ==
            nearby_positions(3, undirected; neighbor_type = :all) ==
            nearby_positions(3, undirected; neighbor_type = :default)
        add_agent!(1, undirected, rand(abmrng(undirected)))
        agent = add_agent!(2, undirected, rand(abmrng(undirected)))
        add_agent!(3, undirected, rand(abmrng(undirected)))
        @test sort!(nearby_positions(agent, undirected)) == [1, 3]
        # We expect id 2 to be included for a grid based search
        @test sort!(collect(nearby_ids(2, undirected))) == [1, 2, 3]
        # But to be excluded if we are looking around it.
        @test sort!(collect(nearby_ids(undirected[2], undirected))) == [1, 3]

        directed = StandardABM(Agent5, GraphSpace(path_digraph(5)), warn_deprecation = false)
        @test nearby_positions(3, directed) == [4]
        @test nearby_positions(1, directed) == [2]
        @test nearby_positions(5, directed) == []
        @test nearby_positions(3, directed; neighbor_type = :default) ==
            nearby_positions(3, directed)
        @test nearby_positions(3, directed; neighbor_type = :in) == [2]
        @test nearby_positions(3, directed; neighbor_type = :out) == [4]
        @test sort!(nearby_positions(3, directed; neighbor_type = :all)) == [2, 4]
        add_agent!(1, directed, rand(abmrng(directed)))
        add_agent!(2, directed, rand(abmrng(directed)))
        add_agent!(3, directed, rand(abmrng(directed)))
        @test sort!(nearby_ids(2, directed)) == [2, 3]
        @test sort!(nearby_ids(2, directed; neighbor_type = :in)) == [1, 2]
        @test sort!(nearby_ids(2, directed; neighbor_type = :all)) == [1, 2, 3]
        @test collect(nearby_ids(directed[2], directed)) == [3]
        @test collect(nearby_ids(directed[2], directed; neighbor_type = :in)) == [1]
        @test sort!(collect(nearby_ids(directed[2], directed; neighbor_type = :all))) ==
            [1, 3]


        ###################################################################################
        # Continuous space

    end

    @agent struct Agent3D(GridAgent{3})
        weight::Float64
    end

    @agent struct Agent63(ContinuousAgent{3, Float64})
        weight::Float64
    end

end

@testset "add/remove agents from the space only" begin
    # `remove_agent_from_space!` and `add_agent_to_space!` are public (#1154): an agent
    # can leave the space while staying in the model, and be put back later.
    setups = (
        ("GridSpace", StandardABM(GridAgent{2}, GridSpace((5, 5)); warn_deprecation = false), (2, 2)),
        ("GridSpaceSingle", StandardABM(GridAgent{2}, GridSpaceSingle((5, 5)); warn_deprecation = false), (2, 2)),
        (
            "ContinuousSpace",
            StandardABM(ContinuousAgent{2, Float64}, ContinuousSpace((5.0, 5.0)); warn_deprecation = false),
            SVector(2.0, 2.0),
        ),
        ("GraphSpace", StandardABM(GraphAgent, GraphSpace(path_graph(5)); warn_deprecation = false), 2),
    )
    for (name, model, pos) in setups
        @testset "$name" begin
            agent = if model isa ABM{<:ContinuousSpace}
                add_agent!(pos, model, SVector(0.0, 0.0))
            else
                add_agent!(pos, model)
            end
            id = agent.id
            @test id in nearby_ids(pos, model, 0)

            @test remove_agent_from_space!(agent, model) === agent
            @test nagents(model) == 1
            @test model[id] === agent
            @test agent.pos == pos
            @test isempty(collect(nearby_ids(pos, model, 0)))
            # the agent is not in the space, so these must not silently succeed
            @test_throws ErrorException remove_agent_from_space!(agent, model)
            @test_throws ErrorException move_agent!(agent, model)

            @test add_agent_to_space!(agent, model) === agent
            @test collect(nearby_ids(pos, model, 0)) == [id]

            # normal removal still works once the agent is back in the space
            remove_agent!(agent, model)
            @test nagents(model) == 0
            @test isempty(collect(nearby_ids(pos, model, 0)))
        end
    end

    @testset "GridSpaceSingle does not clear another agent's position" begin
        model = StandardABM(GridAgent{2}, GridSpaceSingle((5, 5)); warn_deprecation = false)
        a = add_agent!((2, 2), model)
        remove_agent_from_space!(a, model)
        b = add_agent!((2, 2), model)  # b now occupies a's old position
        @test_throws ErrorException remove_agent_from_space!(a, model)
        @test id_in_position((2, 2), model) == b.id
        @test collect(nearby_ids((2, 2), model, 0)) == [b.id]
    end
end

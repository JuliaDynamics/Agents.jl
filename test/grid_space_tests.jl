using Test, Agents, Random
using StableRNGs

@testset "$(SpaceType)" for SpaceType in (GridSpace, GridSpaceSingle)
    @testset "size, dim=$D" for D in (1, 3)
        dims = (fill(5, D)...,)
        for periodic in (true, false)
            space = SpaceType(dims; periodic)
            poss = positions(space)
            @test spacesize(space) == dims
            @test size(poss) == dims
            @test size(space) == dims
        end
        # mixed boundary conditions
        if D > 1
            periodic = ntuple(i -> i == 1 ? true : false, D)
            space = SpaceType(dims; periodic)
            poss = positions(space)
            @test spacesize(space) == dims
            @test size(poss) == dims
            @test size(space) == dims
            get_P(::Union{GridSpace{D, P}, GridSpaceSingle{D, P}}) where {D, P} = P
            @test get_P(space) == periodic
        end
    end

    @testset "add/move/remove" begin
        space = SpaceType((3, 3))
        model = StandardABM(GridAgent{2}, space; rng = StableRNG(42), warn_deprecation = false)
        pos0 = (2, 2)
        agent = add_agent!(pos0, model)
        id0 = agent.id
        @test collect(allids(model)) == [1]
        @test model[1].pos == agent.pos == pos0
        move_agent!(agent, (3, 3), model)
        @test agent.pos == (3, 3)
        move_agent!(agent, model)
        @test agent.pos != (3, 3)
        move_agent!(agent, (2, 2), model)
        remove_agent!(agent, model)
        @test id0 ∉ allids(model)
        # Test move single
        fill_space!(model)
        agent = model[2]
        posx = agent.pos
        remove_agent!(agent, model)
        # now the only position that is left unoccupied is `posx`
        agent = model[3]
        move_agent_single!(agent, model)
        @test agent.pos == posx
        if SpaceType == GridSpaceSingle
            @test_throws ErrorException add_agent!(posx, model)
        end
    end

    @testset "positions + empty" begin
        space = SpaceType((3, 3))
        model = StandardABM(GridAgent{2}, space, warn_deprecation = false)
        empty = collect(empty_positions(model))
        @test length(empty) == 9
        locs_to_add = [1, 2, 3, 4, 5, 6, 9]
        for n in locs_to_add
            add_agent!(empty[n], model)
        end
        # only positions (1,3) and (2,3) should be empty
        @test random_empty(model) ∈ [(1, 3), (2, 3)]
        empty = collect(empty_positions(model))
        @test empty == [(1, 3), (2, 3)]

        pos_map = [
            (1, 1) (1, 2) (1, 3)
            (2, 1) (2, 2) (2, 3)
            (3, 1) (3, 2) (3, 3)
        ]
        @test collect(positions(model)) == pos_map

        random_positions = positions(model, :random)
        @test all(n in pos_map for n in random_positions)

        #test empty_nearby_positions
        empty_near_positions = empty_nearby_positions(model[5], model)
        @test all(n in nearby_positions(model[5], model) for n in empty_near_positions)
        @test all(n in [(1, 3), (2, 3)] for n in empty_near_positions)

        # Also test ids_in_position and agents_in_position for GridSpace
        if SpaceType == GridSpace
            #ids_in_position
            pos1 = ids_in_position((1, 3), model)
            @test isempty(pos1)
            pos2 = ids_in_position((1, 1), model)
            @test length(pos2) == 1
            @test pos2[1] == 1

            @test positions(model, :population) ==
                [pos_map[i] for i in [1, 2, 3, 4, 5, 6, 9, 7, 8]]
            @test length(ids_in_position(pos_map[5], model)) > length(ids_in_position(pos_map[7], model))
            @test_throws ErrorException positions(model, :notreal)

            #agents_in_position
            agent1 = model[1]
            #test for 1 agent in the position
            @test length(agents_in_position(agent1, model)) == 1
            @test collect(agents_in_position(agent1, model))[1] == agent1
            @test length(agents_in_position(agent1.pos, model)) == 1
            @test collect(agents_in_position(agent1.pos, model))[1] == agent1
            #test for 2 agents in the position
            agent2 = add_agent!(agent1.pos, model)
            @test length(agents_in_position(agent1, model)) == 2
            @test collect(agents_in_position(agent1, model))[2] == agent2
            @test length(agents_in_position(agent1.pos, model)) == 2
            @test collect(agents_in_position(agent1.pos, model))[2] == agent2
            #test for no agents in the position
            @test length(agents_in_position((1, 3), model)) == 0
        end
    end

    @testset "Distances" begin
        @testset "Chebyshev Distance" begin
            model = StandardABM(GridAgent{2}, SpaceType((12, 10); metric = :chebyshev, periodic = true), warn_deprecation = false)
            a = add_agent!((1, 6), model)
            b = add_agent!((11, 4), model)
            @test chebyshev_distance(a, b, model) ≈ 2

            model = StandardABM(GridAgent{2}, SpaceType((12, 10); metric = :chebyshev, periodic = false), warn_deprecation = false)
            a = add_agent!((1, 6), model)
            b = add_agent!((11, 4), model)
            @test chebyshev_distance(a, b, model) ≈ 10

            model = StandardABM(GridAgent{2}, SpaceType((10, 10); periodic = (false, true)), warn_deprecation = false)
            a = add_agent!((1, 1), model)
            b = add_agent!((9, 9), model)
            @test chebyshev_distance(a, b, model) ≈ 8
        end
        @testset "Euclidean distance" begin
            model = StandardABM(GridAgent{2}, SpaceType((12, 10); periodic = true), warn_deprecation = false)
            a = add_agent!((1, 6), model)
            b = add_agent!((11, 4), model)
            @test euclidean_distance(a, b, model) ≈ 2.82842712

            model = StandardABM(GridAgent{2}, SpaceType((12, 10); periodic = false), warn_deprecation = false)
            a = add_agent!((1, 6), model)
            b = add_agent!((11, 4), model)
            @test euclidean_distance(a, b, model) ≈ 10.198039

            model = StandardABM(GridAgent{2}, SpaceType((10, 10); periodic = (false, true)), warn_deprecation = false)
            a = add_agent!((1, 1), model)
            b = add_agent!((9, 9), model)
            @test euclidean_distance(a, b, model) ≈ 8.24621125
        end
        @testset "Manhattan Distance" begin
            model = StandardABM(GridAgent{2}, SpaceType((12, 10); metric = :manhattan, periodic = true), warn_deprecation = false)
            a = add_agent!((1, 6), model)
            b = add_agent!((11, 4), model)
            @test manhattan_distance(a, b, model) ≈ 4

            model = StandardABM(GridAgent{2}, SpaceType((12, 10); metric = :manhattan, periodic = false), warn_deprecation = false)
            a = add_agent!((1, 6), model)
            b = add_agent!((11, 4), model)
            @test manhattan_distance(a, b, model) ≈ 12

            model = StandardABM(GridAgent{2}, SpaceType((10, 10); periodic = (false, true)), warn_deprecation = false)
            a = add_agent!((1, 1), model)
            b = add_agent!((9, 9), model)
            @test manhattan_distance(a, b, model) ≈ 10
        end
    end

    @testset "Nearby pos/ids/agents" begin
        metrics = [:euclidean, :manhattan, :chebyshev]
        periodics = [false, true, (true, false)]

        # All following are with r=1
        @testset "periodic=$(periodic)" for periodic in periodics
            @testset "Metric=$(metric)" for metric in metrics
                # To understand where the numbers here are coming from,
                # check out the plot in the docs that shows the metrics
                model = StandardABM(GridAgent{2}, SpaceType((5, 5); metric, periodic), warn_deprecation = false)
                if metric ∈ (:euclidean, :mahnattan) # for r = 1 they give the same
                    @test sort!(collect(nearby_positions((2, 2), model))) ==
                        sort!([(2, 1), (1, 2), (3, 2), (2, 3)])
                    if periodic == false
                        @test sort!(collect(nearby_positions((1, 1), model))) ==
                            sort!([(1, 2), (2, 1)])
                    elseif periodic == true # in periodic case we still have all nearby 4 positions
                        @test sort!(collect(nearby_positions((1, 1), model))) ==
                            sort!([(1, 2), (2, 1), (1, 5), (5, 1)])
                    elseif periodic == (true, false)
                        @test sort!(collect(nearby_positions((1, 1), model))) ==
                            sort!([(1, 2), (2, 1), (5, 1)])
                    end
                elseif metric == :chebyshev
                    @test sort!(collect(nearby_positions((2, 2), model))) ==
                        [(1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3)]
                    if periodic == false
                        @test sort!(collect(nearby_positions((1, 1), model))) ==
                            [(1, 2), (2, 1), (2, 2)]
                    elseif periodic == true
                        @test sort!(collect(nearby_positions((1, 1), model))) ==
                            [(1, 2), (1, 5), (2, 1), (2, 2), (2, 5), (5, 1), (5, 2), (5, 5)]
                    elseif periodic == (true, false)
                        @test sort!(collect(nearby_positions((1, 1), model))) ==
                            [(1, 2), (2, 1), (2, 2), (5, 1), (5, 2)]
                    end
                end

                remove_all!(model)
                add_agent!((1, 1), model)
                a = add_agent!((2, 1), model)
                add_agent!((3, 2), model) # this is neighbor only in chebyshev
                add_agent!((2, 5), model) # this is neighbor in periodic but not in (true,false)

                near_agent = sort!(collect(nearby_ids(a, model)))
                near_pos = sort!(collect(nearby_ids(a.pos, model)))
                @test 2 ∈ near_pos
                @test 2 ∉ near_agent
                @test near_pos == sort!(vcat(near_agent, 2))

                if periodic == false && metric ∈ (:euclidean, :mahnattan)
                    near_agent == [1]
                elseif periodic == true && metric ∈ (:euclidean, :mahnattan)
                    near_agent == [1, 4]
                elseif periodic == (true, false) && metric ∈ (:euclidean, :manhattan)
                    near_agent == [1]
                elseif periodic == false && metric == :chebyshev
                    near_agent == [1, 3]
                elseif periodic == true && metric == :chebyshev
                    near_agent == [1, 3, 4]
                elseif periodic == (true, false) && metric == :chebyshev
                    near_agent == [1, 3]
                end

            end
            # also test larger r. See figure at docs for metrics to get the numbers
            models = [StandardABM(GridAgent{2}, SpaceType((9, 9); metric, periodic), warn_deprecation = false) for metric in metrics]
            for m in models
                fill_space!(m)
            end
            near_pos = [collect(nearby_positions((5, 5), m, 3.4)) for m in models]
            near_ids = [collect(nearby_ids((5, 5), m, 3.4)) for m in models] # this is 1 more
            @test length(near_pos[1]) == length(near_pos[2]) + 4
            @test length(near_pos[3]) == 7^2 - 1
            @test length(near_ids[1]) == length(near_ids[2]) + 4
            @test length(near_ids[1]) == length(near_pos[1]) + 1
            @test length(near_ids[3]) == 7^2
        end

        @testset "radius > space extent" begin
            periodics = [false, true, (true, false, true)]
            @testset "$(periodic)" for periodic in periodics
                model = StandardABM(GridAgent{2}, GridSpace((3, 4, 15); periodic), warn_deprecation = false)
                all_positions = collect(nearby_positions((2, 2, 7), model, 5))
                @test length(all_positions) == 131
                @test length(unique(all_positions)) == 131
                @test min.(all_positions...) == (1, 1, 2) && max.(all_positions...) == (3, 4, 12)
            end
        end
    end

    @testset "$(periodic)" for periodic in (true, false, (true, false))
        @testset "Random nearby" begin
            abm = StandardABM(GridAgent{2}, SpaceType((10, 10), periodic = periodic); rng = StableRNG(42), warn_deprecation = false)
            fill_space!(abm)
            if SpaceType == GridSpace
                fill_space!(abm)
            end
            # test random_id_in_position
            if SpaceType == GridSpace
                pos = abm[1].pos
                valid_ids = ids_in_position(pos, abm)
                random_id = random_id_in_position(pos, abm)
                @test random_id in valid_ids
                t_1(id) = id != abm[1].id
                for alloc in (true, false)
                    random_id = random_id_in_position(pos, abm, t_1, alloc)
                    @test !isnothing(random_id) && random_id != abm[1].pos
                end
            end
            # test random_agent_in_position
            if SpaceType == GridSpace
                pos = abm[1].pos
                valid_agents = agents_in_position(pos, abm)
                random_a = random_agent_in_position(pos, abm)
                @test random_a in valid_agents
                t_2(a) = a != abm[1]
                for alloc in (true, false)
                    random_a = random_agent_in_position(pos, abm, t_2, alloc)
                    @test !isnothing(random_a) && random_a != abm[1]
                end
            end
            # test random_nearby_id
            nearby_id = random_nearby_id(abm[1], abm, 5)
            valid_ids = collect(nearby_ids(abm[1], abm, 5))
            @test nearby_id in valid_ids
            some_ids = valid_ids[1:3]
            f(id) = id in some_ids
            for alloc in (true, false)
                filtered_nearby_id = random_nearby_id(abm[1], abm, 5, f, alloc)
                @test filtered_nearby_id in some_ids
            end
            # test random_nearby_position
            valid_positions = collect(nearby_positions(abm[1].pos, abm, 3))
            nearby_position = random_nearby_position(abm[1].pos, abm, 3)
            @test nearby_position in valid_positions
            some_positions = valid_positions[3:5]
            g(pos) = pos in some_positions
            for alloc in (true, false)
                filtered_nearby_position = random_nearby_position(abm[1].pos, abm, 3, g, alloc)
                @test filtered_nearby_position in some_positions
            end
            # test random_nearby_agent
            valid_agents = collect(nearby_agents(abm[1], abm, 2))
            nearby_agent = random_nearby_agent(abm[1], abm, 2)
            @test nearby_agent in valid_agents
            some_agents = valid_agents[2:4]
            h(agent) = agent in some_agents
            for alloc in (true, false)
                filtered_nearby_agent = random_nearby_agent(abm[1], abm, 2, h, alloc)
                @test filtered_nearby_agent in some_agents
            end
            # test methods after removal of all agents
            remove_all!(abm)
            a = add_agent!((1, 1), abm)
            @test isnothing(random_nearby_id(a, abm))
            @test isnothing(random_nearby_agent(a, abm))
            add_agent!((1, 2), abm)
            add_agent!((2, 1), abm)
            rand_nearby_ids = Set([random_nearby_id(a, abm, 2) for _ in 1:100])
            @test length(rand_nearby_ids) == 2

        end
    end

    @testset "walk!" begin
        # Periodic
        model = StandardABM(GridAgent{2}, GridSpace((3, 3); periodic = true), warn_deprecation = false)
        a = add_agent!((1, 1), model)
        walk!(a, (0, 1), model) # North
        @test a.pos == (1, 2)
        walk!(a, (1, 1), model) # North east
        @test a.pos == (2, 3)
        walk!(a, (1, 0), model) # East
        @test a.pos == (3, 3)
        walk!(a, (2, 0), model) # PBC, East two steps
        @test a.pos == (2, 3)
        walk!(a, (1, -1), model) # South east
        @test a.pos == (3, 2)
        walk!(a, (0, -1), model) # South
        @test a.pos == (3, 1)
        walk!(a, (-1, -1), model) # PBC, South west
        @test a.pos == (2, 3)
        walk!(a, (-1, 0), model) # West
        @test a.pos == (1, 3)
        walk!(a, (0, -8), model) # Round the world, South eight steps
        @test a.pos == (1, 1)
        # if empty
        a = add_agent!((1, 1), model)
        add_agent!((2, 2), model)
        walk!(a, (1, 1), model; ifempty = true)
        @test a.pos == (1, 1)
        walk!(a, (1, 0), model; ifempty = true)
        @test a.pos == (2, 1)
        # aperiodic
        model = StandardABM(GridAgent{2}, GridSpace((3, 3); periodic = false), warn_deprecation = false)
        a = add_agent!((1, 1), model)
        walk!(a, (0, 1), model) # North
        @test a.pos == (1, 2)
        walk!(a, (1, 1), model) # North east
        @test a.pos == (2, 3)
        walk!(a, (1, 0), model) # East
        @test a.pos == (3, 3)
        walk!(a, (1, 0), model) # Boundary, attempt East
        @test a.pos == (3, 3)
        walk!(a, (-5, 0), model) # Boundary, attempt West five steps
        @test a.pos == (1, 3)
        walk!(a, (-1, -1), model) # Boundary in one direction, not in the other, attempt South west
        @test a.pos == (1, 2)
        @test_throws MethodError walk!(a, (1.0, 1.5), model) # Must use Int for gridspace
        # mixed boundary
        model = StandardABM(GridAgent{2}, GridSpace((3, 3); periodic = (true, false)), warn_deprecation = false)
        a = add_agent!((1, 1), model)
        walk!(a, (0, 1), model) # North
        @test a.pos == (1, 2)
        walk!(a, (1, 1), model) # North east
        @test a.pos == (2, 3)
        walk!(a, (1, 0), model) # East
        @test a.pos == (3, 3)
        walk!(a, (1, 0), model) # PBC, East
        @test a.pos == (1, 3)
        walk!(a, (0, 1), model) # Boundary, attempt North
        @test a.pos == (1, 3)
        walk!(a, (-1, -3), model) # PBC West, Boundary South
        @test a.pos == (3, 1)

        # GridSpaceSingle
        model = StandardABM(GridAgent{2}, GridSpaceSingle((5, 5)), warn_deprecation = false)
        a = add_agent!((3, 3), model)
        walk!(a, (1, 1), model)
        a.pos == (4, 4)

        # Just a single sanity test for higher dimensions, just in case
        model = StandardABM(GridAgent{3}, GridSpace((3, 3, 2)), warn_deprecation = false)
        a = add_agent!((1, 1, 1), model)
        walk!(a, (1, 1, 1), model)
        @test a.pos == (2, 2, 2)
    end

    @testset "random walk" begin
        # random walks on grid spaces with euclidean metric are not defined
        space = SpaceType((10, 10), metric = :euclidean)
        model = StandardABM(GridAgent{2}, space, warn_deprecation = false)
        add_agent!(model)
        r = 1.0
        @test_throws ArgumentError randomwalk!(model[1], model, r)

        # chebyshev metric
        space = SpaceType((100, 100), metric = :chebyshev)
        model = StandardABM(GridAgent{2}, space, warn_deprecation = false)
        x₀ = (50, 50)
        add_agent!(x₀, model)
        r = 1.5
        randomwalk!(model[1], model, r)
        x₁ = model[1].pos
        # chebyshev distance after the random step should be 1
        @test maximum(abs.(x₁ .- x₀)) == 1
        # for r < 1 the agent should not move
        r = 0.5
        randomwalk!(model[1], model, r)
        @test model[1].pos == x₁

        # manhattan metric
        space = SpaceType((100, 100), metric = :manhattan)
        model = StandardABM(GridAgent{2}, space, warn_deprecation = false)
        x₀ = (50, 50)
        add_agent!(x₀, model)
        r = 1.5
        randomwalk!(model[1], model, r)
        x₁ = model[1].pos
        # manhattan distance after the random step should be 1
        @test manhattan_distance(x₁, x₀, model) == 1
        # for r < 1 the agent should not move
        r = 0.5
        randomwalk!(model[1], model, r)
        @test model[1].pos == x₁

        space = SpaceType((100, 100), metric = :manhattan)
        model = StandardABM(GridAgent{2}, space, warn_deprecation = false)
        pos = (50, 50)
        add_agent!(pos, model) # agent id = 1
        # fill surrounding positions with other agents
        offsets = [(-1, 0), (1, 0), (0, 1), (0, -1)]
        for β in offsets
            add_agent!(pos .+ β, model)
        end
        if SpaceType == GridSpaceSingle
            # agent 1 should not move since there are no available offsets
            randomwalk!(model[1], model, 1)
            @test model[1].pos == pos
            # the keyword ifempty should have no effect in a GridSpaceSingle
            randomwalk!(model[1], model, 1; ifempty = false)
            @test model[1].pos == pos
            randomwalk!(model[1], model, 1; ifempty = true)
            @test model[1].pos == pos
        elseif SpaceType == GridSpace
            # if ifempty=true (default), agent 1 should not move since there are
            # no available offsets
            randomwalk!(model[1], model, 1)
            @test model[1].pos == pos
            # if ifempty=false, agent 1 will move and occupy
            # the same position as one of the other agents
            randomwalk!(model[1], model, 1; ifempty = false)
            @test model[1].pos ≠ pos
            # 5 agents but only 4 unique positions
            unique_pos = unique([a.pos for a in allagents(model)])
            @test (nagents(model) == 5) && length(unique_pos) == 4
            move_agent!(model[1], pos, model)
        end
        agent_1, agent_2 = model[1], model[2]
        # agent 1 can't move to surronding cells since none is empty
        randomwalk!(agent_1, model, 1; force_motion = true)
        @test agent_1.pos == (50, 50)
        # if agent 2 (49,50) moves, then agent 1 can only move
        # to the position that was just freed
        pos_1, pos_2 = agent_1.pos, agent_2.pos
        randomwalk!(agent_2, model, 1; force_motion = true)
        while agent_1.pos == pos_1
            randomwalk!(agent_1, model, 1)
        end
        @test agent_1.pos == (49, 50)
    end

end

@testset "dimension-dependent distances" begin
    @testset "$(SpaceType), periodic = $(periodic)" for SpaceType in (GridSpace, GridSpaceSingle),
            periodic in (true, false, (true, false))

        dims = (6, 7)
        model = StandardABM(
            GridAgent{2}, SpaceType(dims; periodic, metric = :chebyshev);
            warn_deprecation = false
        )
        for pos in positions(model)
            add_agent!(pos, model)
        end
        wraps = periodic isa Bool ? (periodic, periodic) : periodic
        distance(a, b, i) = wraps[i] ? min(abs(a[i] - b[i]), dims[i] - abs(a[i] - b[i])) : abs(a[i] - b[i])
        # center, corners, and radii that are larger than the space
        for pos in ((3, 4), (1, 1), (6, 7), (1, 4)), r in ((1, 2), (0, 2), (2, 0), (3, 3), (10, 1), (1, 10))
            expected = sort([p for p in positions(model) if all(i -> distance(pos, p, i) <= r[i], 1:2)])
            found = collect(nearby_ids(pos, model, r))
            @test sort([model[id].pos for id in found]) == expected
            @test sort(collect(nearby_positions(pos, model, r))) == filter(!=(pos), expected)
            agent = model[only(a.id for a in allagents(model) if a.pos == pos)]
            @test sort([a.pos for a in nearby_agents(agent, model, r)]) == filter(!=(pos), expected)
            @test random_nearby_position(pos, model, r) in expected
        end
        @test sort(collect(nearby_positions((3, 4), model, (2, 2)))) ==
            sort(collect(nearby_positions((3, 4), model, 2)))
    end
    model = StandardABM(GridAgent{2}, GridSpace((6, 7)); warn_deprecation = false)
    add_agent!((1, 1), model)
    @test collect(nearby_ids((6, 1), model, [(1, 0:1)])) == [1]
    model = StandardABM(GridAgent{2}, GridSpace((6, 7); metric = :euclidean); warn_deprecation = false)
    @test_throws ArgumentError nearby_positions((1, 1), model, (1, 2))
    @test_throws ArgumentError nearby_ids((1, 1), model, (1, 2))
end

@testset "random_nearby_position without nearby positions" begin
    @testset "$(SpaceType), periodic = $(periodic)" for SpaceType in (GridSpace, GridSpaceSingle),
            periodic in (true, false, (true, false))

        space(dims) = SpaceType(dims; periodic, metric = :chebyshev)
        model = StandardABM(GridAgent{2}, space((1, 3)); warn_deprecation = false)
        # we can only move in the second dimension
        for r in ((1, 0), (0, 0), 0)
            @test isnothing(random_nearby_position((1, 1), model, r))
        end
        for r in ((0, 1), (1, 1), 1)
            @test random_nearby_position((1, 2), model, r) in ((1, 1), (1, 3))
        end
        model = StandardABM(GridAgent{2}, space((1, 1)); warn_deprecation = false)
        for r in ((1, 1), 1)
            @test isnothing(random_nearby_position((1, 1), model, r))
        end
    end
end

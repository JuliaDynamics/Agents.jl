export GridAgent, GridPos

"""
    AbstractGridSpace{D,P}
Abstract type for grid-based spaces.
All instances have a field `stored_ids` which is simply the array
whose size is the same as the size of the space and whose cartesian
indices are the possible positions in the space.

Furthermore, all spaces should have at least the fields
* `offsets_within_radius`
* `offsets_within_radius_no_0`
which are `Dict{Float64,Vector{GridPos{D}}}`, mapping radii
to vector of indices within each radius.

`D` is the dimension and `P` is whether the space is periodic (boolean).
"""
abstract type AbstractGridSpace{D, P} <: DiscreteSpace end

const GridPos{D} = NTuple{D, Int}

"""
    GridAgent{D} <: AbstractAgent
The minimal agent struct for usage with `D`-dimensional [`GridSpace`](@ref).
It has an additional `pos::NTuple{D,Int}` field. See also [`@agent`](@ref).
"""
@agent struct GridAgent{D}(NoSpaceAgent)
    pos::NTuple{D, Int}
end

function positions(space::AbstractGridSpace)
    x = CartesianIndices(space.stored_ids)
    return (Tuple(y) for y in x)
end

npositions(space::AbstractGridSpace) = length(space.stored_ids)

# ALright, so here is the design for basic nearby_stuff looping.
# We initialize a vector of tuples of indices within radius `r` from origin position.
# We store this vector. When we have to loop over nearby_stuff, we call this vector
# and add it to the given position. That is what the concrete implementations of
# nearby_stuff do in the concrete spaces files.
# !! Important !! Notice that all implementation of different position metrics
# should start by calling `calculate_hyperrectangle` since the calculated hyperrectagle
# respects the periodicity of the space.

function calculate_hyperrectangle(space::AbstractGridSpace{D, true}, r) where {D}
    space_size = spacesize(space)
    if r < minimum(space_size) ÷ 2
        hyperrect = Iterators.product((-r:r for _ in 1:D)...)
    else
        odd_s, half_s = space_size .% 2, space_size .÷ 2
        r_dims = min.(r, half_s)
        from_to = (
            -rm:(rm - (rm == hs && os == 0))
                for (rm, hs, os) in zip(r_dims, half_s, odd_s)
        )
        hyperrect = Iterators.product(from_to...)
    end
    return hyperrect
end
function calculate_hyperrectangle(space::AbstractGridSpace{D, false}, r) where {D}
    space_size = spacesize(space)
    if r < minimum(space_size)
        hyperrect = Iterators.product((-r:r for _ in 1:D)...)
    else
        r_dims = min.(r, space_size)
        hyperrect = Iterators.product((-rm:rm for rm in r_dims)...)
    end
    return hyperrect
end
function calculate_hyperrectangle(space::AbstractGridSpace{D, P}, r) where {D, P}
    space_size = spacesize(space)
    r_notover = [p_d ? r < s_d ÷ 2 : r < s_d for (p_d, s_d) in zip(P, space_size)]
    if all(r_notover)
        hyperrect = Iterators.product((-r:r for _ in 1:D)...)
    else
        odd_s, half_s = space_size .% 2, space_size .÷ 2
        r_dims_P = min.(r, half_s)
        r_dims_notP = min.(r, space_size)
        from_to = (
            P[i] ?
                (-r_dims_P[i]:(r_dims_P[i] - (r_dims_P[i] == half_s[i] && odd_s[i] == 0))) :
                (-r_dims_notP[i]:r_dims_notP[i]) for i in 1:D
        )
        hyperrect = Iterators.product(from_to...)
    end
    return hyperrect
end

"""
    offsets_within_radius(model::ABM{<:AbstractGridSpace}, r::Real)
The function does two things:
1. If a vector of indices exists in the model, it returns that.
2. If not, it creates this vector, stores it in the model and then returns that.
"""
offsets_within_radius(model::ABM, r::Real) = offsets_within_radius(abmspace(model), r)
function offsets_within_radius(space::AbstractGridSpace{D}, r::Real) where {D}
    i = floor(Int, r + 1)
    offsets = space.offsets_within_radius
    if isassigned(offsets, i)
        βs = offsets[i]
    else
        r₀ = i - 1
        βs = calculate_offsets(space, r₀)
        resize_offsets!(offsets, i)
        offsets[i] = βs
    end
    return βs
end

"""
    offsets_at_radius(model::ABM{<:AbstractGridSpace}, r::Real)
The function does two things:
1. If a vector of indices exists in the model, it returns that.
2. If not, it creates this vector, stores it in the model and then returns that.
"""
offsets_at_radius(model::ABM, r::Real) = offsets_at_radius(abmspace(model), r)
function offsets_at_radius(space::AbstractGridSpace{D}, r::Real) where {D}
    i = floor(Int, r + 1)
    offsets = space.offsets_at_radius
    if isassigned(offsets, i)
        βs = offsets[i]
    else
        r₀ = i - 1
        βs = calculate_offsets(space, r₀)
        if space.metric == :manhattan
            filter!(β -> sum(abs.(β)) == r₀, βs)
        elseif space.metric == :chebyshev
            filter!(β -> maximum(abs.(β)) == r₀, βs)
        end
        resize_offsets!(offsets, i)
        offsets[i] = βs
    end
    return βs
end

function calculate_offsets(space::AbstractGridSpace{D}, r::Int) where {D}
    hyperrect = calculate_hyperrectangle(space, r)
    if space.metric == :euclidean
        βs = [β for β in hyperrect if sum(β .^ 2) ≤ r^2]
    elseif space.metric == :manhattan
        βs = [β for β in hyperrect if sum(abs.(β)) ≤ r]
    elseif space.metric == :chebyshev
        βs = vec([β for β in hyperrect])
    else
        error("Unknown metric type")
    end
    length(βs) == 0 && push!(βs, ntuple(i -> 0, D)) # ensure 0 is there
    return βs
end

function resize_offsets!(offsets, i)
    incr = i - length(offsets)
    return if incr > 0
        resize!(offsets, i)
    end
end

function random_position(model::ABM{<:AbstractGridSpace})
    return Tuple(rand(abmrng(model), CartesianIndices(abmspace(model).stored_ids)))
end

offsets_within_radius_no_0(model::ABM, r::Real) = offsets_within_radius_no_0(abmspace(model), r)
function offsets_within_radius_no_0(space::AbstractGridSpace{D}, r::Real) where {D}
    i = floor(Int, r + 1)
    offsets = space.offsets_within_radius_no_0
    if isassigned(offsets, i)
        βs = offsets[i]
    else
        r₀ = i - 1
        βs = calculate_offsets(space, r₀)
        z = ntuple(i -> 0, D)
        filter!(x -> x ≠ z, βs)
        resize_offsets!(offsets, i)
        offsets[i] = βs
    end
    return βs
end
# Dimension-dependent distances, `r::NTuple{D,Int}`. These are not stored in the space.
function offsets_within_radius(model::ABM, r::NTuple{D, Int}) where {D}
    return offsets_within_radius(abmspace(model), r)
end
function offsets_within_radius(space::AbstractGridSpace{D}, r::NTuple{D, Int}) where {D}
    return calculate_offsets(space, r)
end
function offsets_within_radius_no_0(model::ABM, r::NTuple{D, Int}) where {D}
    return offsets_within_radius_no_0(abmspace(model), r)
end
function offsets_within_radius_no_0(space::AbstractGridSpace{D}, r::NTuple{D, Int}) where {D}
    return filter!(β -> any(!iszero, β), calculate_offsets(space, r))
end

function calculate_offsets(space::AbstractGridSpace{D, P}, r::NTuple{D, Int}) where {D, P}
    check_chebyshev(space)
    space_size = spacesize(space)
    ranges = ntuple(D) do i
        s = space_size[i]
        # in periodic dimensions, do not reach the same position from both sides
        isperiodic = P isa Bool ? P : P[i]
        rᵢ = min(r[i], isperiodic ? s ÷ 2 : s)
        -rᵢ:(rᵢ - (isperiodic && 2rᵢ == s))
    end
    return vec(collect(Iterators.product(ranges...)))
end

function check_chebyshev(space::AbstractGridSpace)
    space.metric == :chebyshev && return
    throw(ArgumentError("Dimension-dependent distances require the `:chebyshev` metric."))
end

# Whether all positions within `r` are inside the space, so that bounds checks can be skipped
@inline is_far_from_walls(pos::NTuple{D, Int}, r::Real, space_size) where {D} =
    all(i -> r < pos[i] <= space_size[i] - r, 1:D)
@inline is_far_from_walls(pos::NTuple{D, Int}, r::NTuple{D, Int}, space_size) where {D} =
    all(i -> r[i] < pos[i] <= space_size[i] - r[i], 1:D)

# `nearby_positions` is easy, uses same code as `neaby_ids` of `GridSpaceSingle` but
# utilizes the above `offsets_within_radius_no_0`. We complicated it a bit more because
# we want to be able to re-use it in `ContinuousSpace`, so we allow it to either
# find positions with the 0 or without.
function nearby_positions(pos::GridPos{D}, model::ABM{<:AbstractGridSpace{D}}, args::Vararg{Any, N}) where {D, N}
    return nearby_positions(pos, abmspace(model), args...)
end
function nearby_positions(
        pos::GridPos{D}, space::AbstractGridSpace{D, true}, r = 1,
        get_indices_f = offsets_within_radius_no_0 # NOT PUBLIC API! For `ContinuousSpace`.
    ) where {D}
    nindices = get_indices_f(space, r)
    space_size = spacesize(space)
    stored_ids = space.stored_ids
    do_bounds = !is_far_from_walls(pos, r, space_size)
    return PeriodicNearbyPositions{D, eltype(nindices), typeof(stored_ids)}(
        pos, length(nindices), nindices, stored_ids, space_size, do_bounds
    )
end
function nearby_positions(
        pos::GridPos{D}, space::AbstractGridSpace{D, false}, r = 1,
        get_indices_f = offsets_within_radius_no_0 # NOT PUBLIC API! For `ContinuousSpace`.
    ) where {D}
    nindices = get_indices_f(space, r)
    space_size = spacesize(space)
    stored_ids = space.stored_ids
    do_bounds = !is_far_from_walls(pos, r, space_size)
    return NonPeriodicNearbyPositions{D, eltype(nindices), typeof(stored_ids)}(
        pos, length(nindices), nindices, stored_ids, space_size, do_bounds
    )
end

# TODO: create custom iterator also for this case
function nearby_positions(
        pos::GridPos{D}, space::AbstractGridSpace{D, P}, r = 1,
        get_indices_f = offsets_within_radius_no_0 # NOT PUBLIC API! For `ContinuousSpace`.
    ) where {D, P}
    stored_ids = space.stored_ids
    nindices = get_indices_f(space, r)
    space_size = size(space)
    # check if we are far from the wall to skip bounds checks
    if is_far_from_walls(pos, r, space_size)
        return (n .+ pos for n in nindices)
    else
        return (
            checkbounds(Bool, stored_ids, (n .+ pos)...) ?
                n .+ pos : mod1.(n .+ pos, space_size)
                for n in nindices
                if all(P[i] || checkbounds(Bool, axes(stored_ids, i), n[i] + pos[i]) for i in 1:D)
        )
    end
end

struct PeriodicNearbyPositions{D, Q, I}
    pos::GridPos{D}
    len::Int
    nindices::Vector{Q}
    stored_ids::I
    space_size::NTuple{D, Int}
    do_bounds::Bool
end
@inline function Base.iterate(iter::PeriodicNearbyPositions, state = 1)
    state > iter.len && return nothing
    @inbounds offset = iter.nindices[state]
    nearby_pos = iter.pos .+ offset
    # check if we are far from the wall to skip bounds checks
    if iter.do_bounds && !checkbounds(Bool, iter.stored_ids, nearby_pos...)
        nearby_pos = mod1.(nearby_pos, iter.space_size)
    end
    return (nearby_pos, state + 1)
end
Base.IteratorSize(::Type{<:PeriodicNearbyPositions}) = Base.HasLength()
Base.length(iter::PeriodicNearbyPositions) = iter.len
Base.eltype(::PeriodicNearbyPositions{D}) where {D} = GridPos{D}

struct NonPeriodicNearbyPositions{D, Q, I}
    pos::GridPos{D}
    len::Int
    nindices::Vector{Q}
    stored_ids::I
    space_size::NTuple{D, Int}
    do_bounds::Bool
end
@inline function Base.iterate(iter::NonPeriodicNearbyPositions, state = 1)
    state > iter.len && return nothing
    @inbounds offset = iter.nindices[state]
    nearby_pos = iter.pos .+ offset
    # check if we are far from the wall to skip bounds checks
    if iter.do_bounds
        while !checkbounds(Bool, iter.stored_ids, nearby_pos...)
            state == iter.len && return nothing
            state += 1
            @inbounds offset = iter.nindices[state]
            nearby_pos = iter.pos .+ offset
        end
    end
    return (nearby_pos, state + 1)
end
Base.IteratorSize(::Type{<:NonPeriodicNearbyPositions}) = Base.SizeUnknown()
Base.eltype(::NonPeriodicNearbyPositions{D}) where {D} = GridPos{D}

# Whether a position in the space has any other position within `r`. All metrics include the
# direct neighbors for `r ≥ 1`, so it is enough to find a dimension in which we can move.
has_nearby_positions(space::AbstractGridSpace, r::Real) = r ≥ 1 && any(>(1), spacesize(space))
has_nearby_positions(space::AbstractGridSpace{D}, r::NTuple{D, Int}) where {D} =
    any(i -> r[i] ≥ 1 && spacesize(space)[i] > 1, 1:D)

function random_nearby_position(pos::GridPos{D}, model::ABM{<:AbstractGridSpace{D, false}}, r = 1; kwargs...) where {D}
    nindices = offsets_within_radius_no_0(abmspace(model), r)
    # without this check, the loop below would never end
    has_nearby_positions(abmspace(model), r) || return nothing
    stored_ids = abmspace(model).stored_ids
    rng = abmrng(model)
    while true
        chosen_offset = rand(rng, nindices)
        chosen_pos = pos .+ chosen_offset
        checkbounds(Bool, stored_ids, chosen_pos...) && return chosen_pos
    end
    return
end

function random_nearby_position(pos::GridPos{D}, model::ABM{<:AbstractGridSpace{D, true}}, r = 1; kwargs...) where {D}
    nindices = offsets_within_radius_no_0(abmspace(model), r)
    has_nearby_positions(abmspace(model), r) || return nothing
    stored_ids = abmspace(model).stored_ids
    chosen_offset = rand(abmrng(model), nindices)
    chosen_pos = pos .+ chosen_offset
    checkbounds(Bool, stored_ids, chosen_pos...) && return chosen_pos
    return mod1.(chosen_pos, spacesize(model))
end

# Mixed periodicity. Without the check, sampling throws an error if there are no offsets.
function random_nearby_position(pos::GridPos{D}, model::ABM{<:AbstractGridSpace{D}}, r = 1; kwargs...) where {D}
    iter = nearby_positions(pos, model, r)
    has_nearby_positions(abmspace(model), r) || return nothing
    return itsample(abmrng(model), iter, StreamSampling.AlgRSWRSKIP())
end

###################################################################
# pretty printing
###################################################################
Base.size(space::AbstractGridSpace) = size(space.stored_ids)
spacesize(space::AbstractGridSpace) = size(space)

function Base.show(io::IO, space::AbstractGridSpace{D, P}) where {D, P}
    name = nameof(typeof(space))
    s = "$name with size $(size(space)), metric=$(space.metric), periodic=$(P)"
    return print(io, s)
end

"""
    AbstractConstraints

Abstract supertype for supervision constraints used by metric learning algorithms
in `MetricLearn.jl` (e.g., pairwise similarity/dissimilarity constraints, triplets).
"""
abstract type AbstractConstraints end

"""
    PairConstraints <: AbstractConstraints

Compact column-friendly representation of pairwise similarity/dissimilarity constraints
over observations indexed `1:n`.

# Fields
- `first::Vector{Int}`: first observation index `i_k` of each pair `k`.
- `second::Vector{Int}`: second observation index `j_k` of each pair `k`.
- `labels::Vector{Int8}`: binary constraint labels, `+1` for similar pairs and `-1`
  for dissimilar pairs.

# Constructors
- `PairConstraints(first, second, labels)`
- `PairConstraints(pairs::AbstractVector{<:Tuple{Integer, Integer}}, labels)`
- `PairConstraints(pairs::AbstractMatrix{<:Integer}, labels)` — expects a column-major
  `(2, m)` matrix where column `k` holds `[i_k, j_k]`.
"""
struct PairConstraints <: AbstractConstraints
    first::Vector{Int}
    second::Vector{Int}
    labels::Vector{Int8}

    function PairConstraints(
        first::Vector{Int},
        second::Vector{Int},
        labels::Vector{Int8},
    )
        m = length(labels)
        if length(first) != m || length(second) != m
            throw(DimensionMismatch(
                "Constraint index vectors and labels must have equal length, got " *
                "($(length(first)), $(length(second)), $m).",
            ))
        end
        @inbounds for k in 1:m
            if first[k] < 1 || second[k] < 1
                throw(ArgumentError(
                    "Pair indices must be positive (>= 1), got ($(first[k]), $(second[k])) at position $k.",
                ))
            end
            yk = labels[k]
            if yk != Int8(1) && yk != Int8(-1)
                throw(ArgumentError(
                    "Pair constraint labels must be +1 (similar) or -1 (dissimilar), got $yk at position $k.",
                ))
            end
        end
        return new(first, second, labels)
    end
end

function _convert_pair_labels(y_pairs::AbstractVector{<:Real})::Vector{Int8}
    m = length(y_pairs)
    labels = Vector{Int8}(undef, m)
    @inbounds for k in 1:m
        yk = y_pairs[k]
        if yk == 1
            labels[k] = Int8(1)
        elseif yk == -1
            labels[k] = Int8(-1)
        else
            throw(ArgumentError(
                "Pair constraint labels must be +1 (similar) or -1 (dissimilar), got $yk at position $k.",
            ))
        end
    end
    return labels
end

function PairConstraints(
    first::AbstractVector{<:Integer},
    second::AbstractVector{<:Integer},
    y_pairs::AbstractVector{<:Real},
)
    m = length(y_pairs)
    if length(first) != m || length(second) != m
        throw(DimensionMismatch(
            "Constraint index vectors and labels must have equal length, got " *
            "($(length(first)), $(length(second)), $m).",
        ))
    end
    f = Vector{Int}(undef, m)
    s = Vector{Int}(undef, m)
    @inbounds for k in 1:m
        f[k] = Int(first[k])
        s[k] = Int(second[k])
    end
    return PairConstraints(f, s, _convert_pair_labels(y_pairs))
end

function PairConstraints(
    pairs::AbstractVector{<:Tuple{Integer, Integer}},
    y_pairs::AbstractVector{<:Real},
)
    m = length(pairs)
    if length(y_pairs) != m
        throw(DimensionMismatch(
            "Number of pairs ($m) must match length of y_pairs ($(length(y_pairs))).",
        ))
    end
    f = Vector{Int}(undef, m)
    s = Vector{Int}(undef, m)
    @inbounds for k in 1:m
        i, j = pairs[k]
        f[k] = Int(i)
        s[k] = Int(j)
    end
    return PairConstraints(f, s, _convert_pair_labels(y_pairs))
end

function PairConstraints(
    pairs::AbstractMatrix{<:Integer},
    y_pairs::AbstractVector{<:Real},
)
    if size(pairs, 1) != 2
        throw(DimensionMismatch(
            "Column-major pair index matrix must have 2 rows, got size $(size(pairs)).",
        ))
    end
    m = size(pairs, 2)
    if length(y_pairs) != m
        throw(DimensionMismatch(
            "Number of pair columns ($m) must match length of y_pairs ($(length(y_pairs))).",
        ))
    end
    f = Vector{Int}(undef, m)
    s = Vector{Int}(undef, m)
    @inbounds for k in 1:m
        f[k] = Int(pairs[1, k])
        s[k] = Int(pairs[2, k])
    end
    return PairConstraints(f, s, _convert_pair_labels(y_pairs))
end

Base.length(c::PairConstraints) = length(c.labels)
Base.isempty(c::PairConstraints) = isempty(c.labels)
Base.eltype(::Type{PairConstraints}) = Tuple{Tuple{Int, Int}, Int8}

@inline function Base.getindex(c::PairConstraints, k::Int)
    return ((c.first[k], c.second[k]), c.labels[k])
end

@inline function Base.iterate(c::PairConstraints, state::Int=1)
    state > length(c.labels) && return nothing
    return (c[state], state + 1)
end

function Base.show(io::IO, c::PairConstraints)
    m = length(c.labels)
    n_sim = count(==(Int8(1)), c.labels)
    n_dis = m - n_sim
    print(io, "PairConstraints(n=", m, ", similar=", n_sim, ", dissimilar=", n_dis, ")")
end

"""
    validate_constraints(c::PairConstraints, n::Int)

Validate that `c` is non-empty and that all pair indices lie in `1:n`.
"""
function validate_constraints(c::PairConstraints, n::Int)
    m = length(c.labels)
    if m < 1
        throw(ArgumentError("At least one pair constraint is required, got 0."))
    end
    @inbounds for k in 1:m
        i = c.first[k]
        j = c.second[k]
        if i < 1 || i > n || j < 1 || j > n
            throw(ArgumentError(
                "Pair index ($i, $j) at position $k is out of bounds for n = $n samples.",
            ))
        end
    end
    return nothing
end

# Sample a weighted index in 1:length(cumweights) given positive cumulative integer weights.
@inline function _sample_weighted_index(rng::AbstractRNG, cumweights::Vector{Int})::Int
    total = cumweights[end]
    r = rand(rng, 1:total)
    return searchsortedfirst(cumweights, r)
end

function _sample_similar_pairs(
    groups::Vector{Vector{Int}},
    target::Int,
    max_pos::Int,
    rng::AbstractRNG,
)::Tuple{Vector{Int}, Vector{Int}}
    f = Vector{Int}(undef, target)
    s = Vector{Int}(undef, target)
    target == 0 && return (f, s)

    if target > max_pos ÷ 2
        # Dense regime: enumerate all unordered similar pairs and take a partial Fisher-Yates sample
        all_f = Vector{Int}(undef, max_pos)
        all_s = Vector{Int}(undef, max_pos)
        pos = 0
        @inbounds for g in groups
            ng = length(g)
            for a in 1:(ng - 1)
                ia = g[a]
                for b in (a + 1):ng
                    pos += 1
                    all_f[pos] = ia
                    all_s[pos] = g[b]
                end
            end
        end
        @inbounds for k in 1:target
            idx = rand(rng, k:max_pos)
            f[k] = all_f[idx]
            s[k] = all_s[idx]
            all_f[idx] = all_f[k]
            all_s[idx] = all_s[k]
        end
        return (f, s)
    end

    # Sparse regime: exact uniform sampling over all unordered similar pairs via class weights
    multi_groups = Vector{Vector{Int}}()
    cumw = Vector{Int}()
    acc = 0
    for g in groups
        ng = length(g)
        if ng >= 2
            acc += (ng * (ng - 1)) ÷ 2
            push!(multi_groups, g)
            push!(cumw, acc)
        end
    end

    seen = Set{Tuple{Int, Int}}()
    sizehint!(seen, target)
    count_added = 0
    @inbounds while count_added < target
        c = _sample_weighted_index(rng, cumw)
        g = multi_groups[c]
        ng = length(g)
        a = rand(rng, 1:ng)
        b = rand(rng, 1:(ng - 1))
        if b >= a
            b += 1
        end
        i = g[a]
        j = g[b]
        key = i < j ? (i, j) : (j, i)
        if !(key in seen)
            push!(seen, key)
            count_added += 1
            f[count_added] = key[1]
            s[count_added] = key[2]
        end
    end
    return (f, s)
end

function _sample_dissimilar_pairs(
    groups::Vector{Vector{Int}},
    n::Int,
    target::Int,
    max_neg::Int,
    rng::AbstractRNG,
)::Tuple{Vector{Int}, Vector{Int}}
    f = Vector{Int}(undef, target)
    s = Vector{Int}(undef, target)
    target == 0 && return (f, s)

    n_classes = length(groups)
    if target > max_neg ÷ 2
        # Dense regime: enumerate all unordered dissimilar pairs and take a partial Fisher-Yates sample
        all_f = Vector{Int}(undef, max_neg)
        all_s = Vector{Int}(undef, max_neg)
        pos = 0
        @inbounds for c1 in 1:(n_classes - 1)
            g1 = groups[c1]
            for c2 in (c1 + 1):n_classes
                g2 = groups[c2]
                for i in g1
                    for j in g2
                        pos += 1
                        if i < j
                            all_f[pos] = i
                            all_s[pos] = j
                        else
                            all_f[pos] = j
                            all_s[pos] = i
                        end
                    end
                end
            end
        end
        @inbounds for k in 1:target
            idx = rand(rng, k:max_neg)
            f[k] = all_f[idx]
            s[k] = all_s[idx]
            all_f[idx] = all_f[k]
            all_s[idx] = all_s[k]
        end
        return (f, s)
    end

    # Sparse regime: exact uniform sampling over all dissimilar pairs in O(C) time
    # P(c1) ∝ |G_{c1}| * (n - |G_{c1}|), P(c2 | c1) ∝ |G_{c2}| for c2 != c1
    cumw_c1 = Vector{Int}(undef, n_classes)
    acc = 0
    @inbounds for c in 1:n_classes
        ng = length(groups[c])
        acc += ng * (n - ng)
        cumw_c1[c] = acc
    end

    seen = Set{Tuple{Int, Int}}()
    sizehint!(seen, target)
    count_added = 0
    @inbounds while count_added < target
        c1 = _sample_weighted_index(rng, cumw_c1)
        g1 = groups[c1]
        # Pick c2 != c1 with probability proportional to |G_{c2}|
        rem_total = n - length(g1)
        r = rand(rng, 1:rem_total)
        c2 = 0
        acc2 = 0
        for c in 1:n_classes
            c == c1 && continue
            acc2 += length(groups[c])
            if r <= acc2
                c2 = c
                break
            end
        end
        g2 = groups[c2]
        i = g1[rand(rng, 1:length(g1))]
        j = g2[rand(rng, 1:length(g2))]
        key = i < j ? (i, j) : (j, i)
        if !(key in seen)
            push!(seen, key)
            count_added += 1
            f[count_added] = key[1]
            s[count_added] = key[2]
        end
    end
    return (f, s)
end

"""
    generate_pair_constraints(
        y::AbstractVector;
        num_constraints::Union{Nothing, Integer}=nothing,
        same_class_ratio::Real=0.5,
        rng::AbstractRNG=Random.default_rng(),
    ) -> PairConstraints

Sample unique pairwise similarity (`+1`) and dissimilarity (`-1`) constraints uniformly
from a class label vector `y` using the reproducible random number generator `rng`.

# Keyword Arguments
- `num_constraints::Union{Nothing, Integer}=nothing`: target number of pairs to sample.
  When `nothing`, defaults to `20 * C^2` where `C` is the number of distinct classes
  (following Davis et al., ICML 2007), capped at the number of unique available pairs.
- `same_class_ratio::Real=0.5`: fraction of constraints drawn from same-class pairs
  (must lie in `[0, 1]`).
- `rng::AbstractRNG=Random.default_rng()`: RNG controlling pair selection and ordering.
"""
function generate_pair_constraints(
    y::AbstractVector;
    num_constraints::Union{Nothing, Integer}=nothing,
    same_class_ratio::Real=0.5,
    rng::AbstractRNG=Random.default_rng(),
)::PairConstraints
    n = length(y)
    if n < 2
        throw(ArgumentError("At least 2 labeled samples are required, got $n."))
    end
    ratio = Float64(same_class_ratio)
    if !isfinite(ratio) || ratio < 0.0 || ratio > 1.0
        throw(ArgumentError("same_class_ratio must lie in [0, 1], got $same_class_ratio."))
    end

    # Deterministic first-seen class grouping (avoids non-deterministic Dict iteration order)
    label_to_id = Dict{eltype(y), Int}()
    groups = Vector{Vector{Int}}()
    @inbounds for i in 1:n
        lbl = y[i]
        cid = get(label_to_id, lbl, 0)
        if cid == 0
            cid = length(groups) + 1
            label_to_id[lbl] = cid
            push!(groups, Int[i])
        else
            push!(groups[cid], i)
        end
    end

    n_classes = length(groups)
    m = if isnothing(num_constraints)
        20 * n_classes * n_classes
    else
        m_val = Int(num_constraints)
        if m_val < 1
            throw(ArgumentError("num_constraints must be >= 1, got $num_constraints."))
        end
        m_val
    end

    max_pos = 0
    @inbounds for g in groups
        ng = length(g)
        max_pos += (ng * (ng - 1)) ÷ 2
    end
    total_pairs = (n * (n - 1)) ÷ 2
    max_neg = total_pairs - max_pos

    n_pos_req = round(Int, ratio * m)
    n_neg_req = m - n_pos_req

    if n_pos_req > 0 && max_pos == 0
        throw(ArgumentError(
            "Cannot generate similar pairs: no class has at least 2 observations.",
        ))
    end
    if n_neg_req > 0 && max_neg == 0
        throw(ArgumentError(
            "Cannot generate dissimilar pairs: at least 2 distinct classes are required.",
        ))
    end

    actual_pos = min(n_pos_req, max_pos)
    actual_neg = min(n_neg_req, max_neg)

    f_pos, s_pos = _sample_similar_pairs(groups, actual_pos, max_pos, rng)
    f_neg, s_neg = _sample_dissimilar_pairs(groups, n, actual_neg, max_neg, rng)

    total = actual_pos + actual_neg
    first_idx = Vector{Int}(undef, total)
    second_idx = Vector{Int}(undef, total)
    labels = Vector{Int8}(undef, total)

    @inbounds for k in 1:actual_pos
        first_idx[k] = f_pos[k]
        second_idx[k] = s_pos[k]
        labels[k] = Int8(1)
    end
    @inbounds for k in 1:actual_neg
        idx = actual_pos + k
        first_idx[idx] = f_neg[k]
        second_idx[idx] = s_neg[k]
        labels[idx] = Int8(-1)
    end

    # Shuffle constraint order reproducibly so similar/dissimilar updates interleave
    @inbounds for k in total:-1:2
        j = rand(rng, 1:k)
        first_idx[k], first_idx[j] = first_idx[j], first_idx[k]
        second_idx[k], second_idx[j] = second_idx[j], second_idx[k]
        labels[k], labels[j] = labels[j], labels[k]
    end

    return PairConstraints(first_idx, second_idx, labels)
end

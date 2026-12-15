#some sort of conflict here 
#if this is included after sobolevchebyshev.jl, hsobolevchebyshev() errors out
using ApproxFun, BandedMatrices, FastTransforms, HierarchicalMatrices, LinearAlgebra, LowRankApprox, Plots, PyPlot

struct SobolevHierarchicalMatrix{T, AT<:AbstractHierarchicalMatrix{T}}
    A::AT
    s::Int 
    n::Int

    function SobolevHierarchicalMatrix{T, AT}(A::AT, s::Int, n::Int) where {T, AT}
        @assert HierarchicalMatrices.blocksize(A) == (2, 2) 

        new{T, AT}(A, s, n)
    end
end

SobolevHierarchicalMatrix(A::AT, s::Int, n::Int) where {T, AT <: AbstractHierarchicalMatrix{T}} = SobolevHierarchicalMatrix{T, AT}(A, s, n)

@inline blocksize(W::SobolevHierarchicalMatrix) = HierarchicalMatrices.blocksize(W.A)
@inline size(W::SobolevHierarchicalMatrix) = HierarchicalMatrices.size(W.A)

struct QuasiseparableTriangular{T, GT<:AbstractMatrix{T}, HT<:AbstractMatrix{T}} <: AbstractMatrix{T}
    G::GT
    H::HT
    r::Int
    n::Int
    hi::Bool

    function QuasiseparableTriangular{T, GT, HT}(G::GT, H::HT, r::Int, n::Int, hi::Bool) where {T, GT, HT}
        error = 0

        #display(Base.size(G))
        #display(Base.size(H))

        if Base.size(G, 1) != n || Base.size(G, 2) != r
            println(stderr, "ERROR: incorrect dimensions of G")
            error = 1
        end

        if Base.size(H, 1) != n || Base.size(H, 2) != r
            println(stderr, "ERROR: incorrect dimensions of H")
            error = 1
        end

        if error != 0

        end

        new{T, GT, HT}(G, H, r, n, hi)
    end

end

QuasiseparableTriangular(G::GT, H::HT, r::Int, n::Int, hi::Bool) where {T, GT<:AbstractMatrix{T}, HT<:AbstractMatrix{T}} = QuasiseparableTriangular{T, GT, HT}(G, H, r, n, hi)

struct QuasiseparableMatrix{T, GT<:AbstractMatrix{T}, HT<:AbstractMatrix{T}, UT<:AbstractMatrix{T}, VT<:AbstractMatrix{T}} <: AbstractMatrix{T}
    G::GT 
    H::HT 
    D::Diagonal{T, Vector{T}} 
    U::UT 
    V::VT 
    r1::Int 
    r2::Int 
    n::Int
    diag::Bool 

    function QuasiseparableMatrix{T, GT, HT, UT, VT}(G::GT, H::HT, D::Diagonal{T, Vector{T}}, U::UT, V::VT, r1::Int, r2::Int, n::Int, diag::Bool) where {T, GT, HT, UT, VT} 
        if Base.size(G, 1) != n || Base.size(G, 2) != r1
            println(stderr, "ERROR: incorrect dimensions of G")
            error = 1
        end

        if Base.size(H, 1) != n || Base.size(H, 2) != r1
            println(stderr, "ERROR: incorrect dimensions of H")
            error = 1
        end

        if Base.size(U, 1) != n || Base.size(U, 2) != r2
            println(stderr, "ERROR: incorrect dimensions of G")
            error = 1
        end

        if Base.size(V, 1) != n || Base.size(V, 2) != r2
            println(stderr, "ERROR: incorrect dimensions of H")
            error = 1
        end 

        if Base.size(D, 1) != n || Base.size(D, 2) != n 
            println(stderr, "ERROR: incorrect dimensions of D")
            error = 1
        end

        if !diag 
            D = Diagonal(zeros(T, n)) 
        end 

        new{T, GT, HT, UT, VT}(G, H, D, U, V, r1, r2, n, diag)
    end
end

QuasiseparableMatrix(G::GT, H::HT, D::Diagonal{T, Vector{T}}, U::UT, V::VT, r1::Int, r2::Int, n::Int, diag::Bool) where {T, GT<:AbstractMatrix{T}, HT<:AbstractMatrix{T}, UT<:AbstractMatrix{T}, VT<:AbstractMatrix{T}} = QuasiseparableMatrix{T, GT, HT, UT, VT}(G, H, D, U, V, r1, r2, n, diag)

function size(A::QuasiseparableTriangular{T, GT, HT}, d::Int) where {T, GT, HT}
    if d == 1
        return A.n
    elseif d == 2
        return A.n
    else
        println(stderr, "Parameter d passed to size(A::UpperQuasiseparableMatrix{T, GT, HT}, d::Int) must be either 1 or 2.")
        exit(1)
    end
    return 0
end

function size(A::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT} 
    return (A.n, A.n)
end

function size(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, d::Int) where {T, GT, HT, UT, VT} 
    if d == 1 
        return A.n 
    elseif d == 2 
        return A.n 
    else 
        println(stderr, "Parameter d passed to size(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, d::Int) must be either 1 or 2.")
        exit(1)
    end 

    return 0
end

function size(A::QuasiseparableMatrix{T, GT, HT, UT, VT}) where {T, GT, HT, UT, VT} 
    return (A.n, A.n)
end

function getblock(A::QuasiseparableTriangular{T, GT, HT}, i::Int, j::Int) where {T, GT, HT}
    G = A.G 
    H = A.H 
    r = A.r 
    n = A.n
    hi = A.hi
    k = n >> 1
    @assert 1 <= i <= 2 && 1 <= j <= 2
    if i == 1 && j == 1
        return QuasiseparableTriangular(G[1:k, :], H[1:k, :], r, k, hi)
    elseif i == 1 && j == 2
        if hi 
            return HierarchicalMatrices.LowRankMatrix(G[1:k, :], Diagonal(ones(T, r)), H[k+1:n, :])
        else 
            return HierarchicalMatrices.LowRankMatrix(zeros(T, k, 1), Diagonal(zeros(T, 1)), zeros(T, n - k, 1))
        end
    elseif i == 2 && j == 1 
        if hi 
            return HierarchicalMatrices.LowRankMatrix(zeros(T, n - k, 1), Diagonal(zeros(T, 1)), zeros(T, k, 1))
        else
            return HierarchicalMatrices.LowRankMatrix(G[k+1:n, :], Diagonal(ones(T, r)), H[1:k, :])
        end
    elseif i == 2 && j == 2 
        return QuasiseparableTriangular(G[k+1:n, :], H[k+1:n, :], r, n - k, hi)
    end
end

function getblock(A::QuasiseparableTriangular{T, GT, HT}, loi::Int, hii::Int, loj::Int, hij::Int) where {T, GT, HT} 
    G = A.G 
    H = A.H 
    r = A.r 
    n = A.n
    hi = A.hi 
    
    if loj > hii && hi 
        return HierarchicalMatrices.LowRankMatrix(G[loi:hii, :], Diagonal(ones(T, r)), H[loj:hij, :]) 
    elseif loj > hii && !hi 
        return HierarchicalMatrices.LowRankMatrix(zeros(T, k, 1), Diagonal(zeros(T, 1)), zeros(T, k, 1))
    elseif loi > hij && hi 
        return HierarchicalMatrices.LowRankMatrix(zeros(T, k, 1), Diagonal(zeros(T, 1)), zeros(T, k, 1))
    elseif loi > hij && !hi 
        return HierarchicalMatrices.LowRankMatrix(G[loi:hii, :], Diagonal(ones(T, r)), H[loj:hij, :])
    else 
        return triu(A.G[loi:hii, :]*A.H[loj:hij, :]')
    end
end

function getblock(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, i::Int, j::Int) where {T, GT, HT, UT, VT}
    G = A.G 
    H = A.H 
    D = A.D 
    U = A.U 
    V = A.V 
    r1 = A.r1 
    r2 = A.r2 
    n = A.n
    diag = A.diag
    k = n >> 1
    @assert 1 <= i <= 2 && 1 <= j <= 2
    if i == 1 && j == 1
        return QuasiseparableMatrix(G[1:k, :], H[1:k, :], Diagonal(D.diag[1:k]), U[1:k, :], V[1:k, :], r1, r2, k, diag)
    elseif i == 1 && j == 2
        return HierarchicalMatrices.LowRankMatrix(U[1:k, :], Diagonal(ones(T, r2)), V[k+1:n, :])
    elseif i == 2 && j == 1 
        return HierarchicalMatrices.LowRankMatrix(G[k+1:n, :], Diagonal(ones(T, r1)), H[1:k, :])
    elseif i == 2 && j == 2 
        return QuasiseparableMatrix(G[k+1:n, :], H[k+1:n, :], Diagonal(D.diag[k+1:n]), U[k+1:n, :], V[k+1:n, :], r1, r2, n - k, diag)
    end
end

function getblock(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, loi::Int, hii::Int, loj::Int, hij::Int) where {T, GT, HT, UT, VT} 
    G = A.G 
    H = A.H 
    U = A.U 
    V = A.V 
    r1 = A.r1 
    r2 = A.r2 
    n = A.n
    hi = A.hi 

    if loj > hii
        return HierarchicalMatrices.LowRankMatrix(U[loi:hii, :], Diagonal(ones(T, r2)), V[loj:hij, :])
    elseif loi > hij
        return HierarchicalMatrices.LowRankMatrix(G[loi:hii, :], Diagonal(ones(T, r1)), H[loj:hij, :]) 
    else 
        println(stderr, "Block crosses the diagonal.")
        return Nothing 
    end
end

function Matrix(A::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT} 
    G = A.G 
    H = A.H 

    if A.hi 
        M = triu(G*H') 
    else 
        M = tril(G*H')
    end

    return M
end

function Matrix(A::QuasiseparableMatrix{T, GT, HT, UT, VT}) where {T, GT, HT, UT, VT}
    G = A.G 
    H = A.H 
    D = A.D
    U = A.U 
    V = A.V 
    n = A.n

    M = tril(G*H') + triu(U*V') 

    for i in 1:n 
        M[i, i] = D[i, i]
    end

    return M
end

function getindex(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, i::Int, j::Int) where {T, GT, HT, UT, VT} 
    G = A.G 
    H = A.H 
    D = A.D
    U = A.U 
    V = A.V
    n = A.n 

    @assert i >= 1 && i <= n 
    @assert j >= 1 && j <= n 

    if i > j 
        return dot(G[i, :], H[j, :])
    elseif i < j 
        return dot(U[i, :], V[j, :])
    else 
        return D[i, j]
    end
end

function quasiseparableadjoint(A::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT} 
    return QuasiseparableTriangular(A.H, A.G, A.r, A.n, !A.hi)
end

function quasiseparableadjoint(A::QuasiseparableMatrix{T, GT, HT, UT, VT}) where {T, GT, HT, UT, VT} 
    return QuasiseparableMatrix(A.V, A.U, A.D, A.H, A.G, A.r2, A.r1, A.n, A.diag)
end 

#implement Eidelman and Gohberg's matrix-vector multiplication as per Algorithm 4.4
function qmatvec(A::QuasiseparableTriangular{T, GT, HT}, x::Vector{T}) where {T, GT, HT}
    hi = A.hi
    n = A.n
    r = A.r
    y = zeros(T, n)
    z = zeros(T, r)
    G = A.G 
    H = A.H

    if hi 
        for i in n-1:-1:1
            z = z + x[i + 1]*H[i + 1, :]
            y[i] = dot(G[i, :], z)
        end
    else 
        for i in 2:n 
            z = z + x[i - 1]*H[i - 1, :]
            y[i] = dot(G[i, :], z)
            #println("check")
        end
    end

    return y
end

function qmatvec(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, x::Vector{T}) where {T, GT, HT, UT, VT} 
    @assert size(A, 2) == length(x)
    G = A.G 
    H = A.H 
    D = A.D 
    U = A.U 
    V = A.V 
    r1 = A.r1 
    r2 = A.r2 
    n = A.n
    diag = A.diag 

    yl = zeros(T, n) 
    yd = zeros(T, n) 
    yu = zeros(T, n) 

    z = zeros(T, r1)
    w = zeros(T, r2)

    if r1 > 0 
        for i in 2:n 
            z = z + x[i - 1]*H[i - 1, :]
            yl[i] = dot(G[i, :], z)
            #println("check")
        end
    end 

    if diag 
        yd = D*x 
    end

    if r2 > 0 
        for i in n-1:-1:1
            w = w + x[i + 1]*V[i + 1, :]
            yu[i] = dot(U[i, :], w)
        end
    end

    return yl + yd + yu
end

function qh_block_mult(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, ia::Int, ja::Int, B::HierarchicalMatrix{T}, ib::Int, jb::Int) where {T, GT, HT, UT, VT}
    kb = B.assigned[ib, jb]
    n = A.n
    k = n >> 1

    if ia != ja 
        ka = 2 
    elseif ia == ja 
        ka = 1
    end

    Ablk = getblock(A, ia, ja)

    if ka == 0 || kb == 0
        return HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
    elseif ka == 1
        if kb == 1
            return qhmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return qhmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            return qhmul(Ablk, B.Matrixblocks[ib, jb])
        end
    elseif ka == 2
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    elseif ka == 3
        if kb == 1
            return Ablk*B.HierarchicalMatrixblocks[ib, jb]
        elseif kb == 2
            Bblk = B.LowRankMatrixblocks[ib, jb]
            return Ablk*Bblk
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    end
end

function qh_block_mult(A::QuasiseparableTriangular{T, GT, HT}, ia::Int, ja::Int, B::HierarchicalMatrix{T}, ib::Int, jb::Int) where {T, GT, HT}
    @assert A.n == HierarchicalMatrices.size(B, 1) 
    @assert HierarchicalMatrices.size(B, 1) == HierarchicalMatrices.size(B, 2)
    kb = B.assigned[ib, jb]
    n = A.n
    k = n >> 1

    if ia != ja 
        ka = 2 
    elseif ia == ja 
        ka = 1
    end

    Ablk = getblock(A, ia, ja)

    

    #T = promote_type(T1, T2)
    #println("")
    #println("block_mult")
    #println(ia)
    #println(ja)
    #println(ib)
    #println(jb)
    #println(ka)
    #println(kb)
    #println("")
    #println(Base.size(A))
    #println(Base.size(B))

    if ka == 0 || kb == 0
        return HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
    elseif ka == 1
        if kb == 1
            return qhmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return qhmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            return qhmul(Ablk, B.Matrixblocks[ib, jb])
        end
    elseif ka == 2
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    elseif ka == 3
        if kb == 1
            return Ablk*B.HierarchicalMatrixblocks[ib, jb]
        elseif kb == 2
            Bblk = B.LowRankMatrixblocks[ib, jb]
            return Ablk*Bblk
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    end
end

function qh_block_mult(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, ia::Int, ja::Int, B::SobolevHierarchicalMatrix{T}, ib::Int, jb::Int) where {T, GT, HT, UT, VT} 
    n = B.n
    s = B.s
    B = B.A

    @assert A.n == n 
    @assert size(A, 1) == size(A, 2)
    @assert n == HierarchicalMatrices.size(B, 1)
    @assert HierarchicalMatrices.size(B, 1) == HierarchicalMatrices.size(B, 2)
    

    kb = B.assigned[ib, jb]

    if ia == 1 && ja == 1 
        Ablk = Matrix(QuasiseparableMatrix(A.G[1:s, :], A.H[1:s, :], Diagonal(A.D.diag[1:s]), A.U[1:s, :], A.V[1:s, :], A.r1, A.r2, s, A.diag))
        ka = 3
    elseif ia == 1 && ja == 2 
        Ablk = A.U[1:s, :]*A.V[s+1:n, :]'
        #Ablk = HierarchicalMatrices.LowRankMatrix(A.U[1:s, :], Diagonal(ones(T, A.r2)), A.V[s+1:n, :])
        ka = 3
    elseif ia == 2 && ja == 1 
        Ablk = A.G[s+1:n, :]*A.H[1:s, :]'
        ka = 3
    elseif ia == 2 && ja == 2 
        Ablk = QuasiseparableMatrix(A.G[s+1:n, :], A.H[s+1:n, :], Diagonal(A.D.diag[s+1:n]), A.U[s+1:n, :], A.V[s+1:n, :], A.r1, A.r2, n - s, A.diag)
        ka = 1
    end

    

    #Ablk = getblock(A, ia, ja)

    #T = promote_type(T1, T2)
    #println("")
    #println("block_mult")
    #println(ia)
    #println(ja)
    #println(ib)
    #println(jb)
    #println(ka)
    #println(kb)
    #println("")
    #println(Base.size(A))
    #println(Base.size(B))

    if ka == 0 || kb == 0
        return HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
    elseif ka == 1
        if kb == 1
            return qhmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return qhmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            return qhmul(Ablk, B.Matrixblocks[ib, jb])
        end
    elseif ka == 2
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    elseif ka == 3
        if ia == 2 && ja == 1 && ib == 1 && jb == 2 
            if kb == 2  
                return Ablk*B.LowRankMatrixblocks[1, 2]
            elseif kb == 3 
                return HierarchicalMatrices.LowRankMatrix(Ablk, Diagonal(ones(T, s)), B.Matrixblocks[1, 2]) 
            end 
        end 

        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            Bblk = B.LowRankMatrixblocks[ib, jb]
            return Ablk*Bblk
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    end
end

function qh_block_mult(A::QuasiseparableTriangular{T, GT, HT}, ia::Int, ja::Int, B::SobolevHierarchicalMatrix{T}, ib::Int, jb::Int) where {T, GT, HT} 
    n = B.n
    s = B.s
    B = B.A
    

    kb = B.assigned[ib, jb]

    if ia == 1 && ja == 1 
        Ablk = Matrix(QuasiseparableTriangular(A.G[1:s, :], A.H[1:s, :], A.r, s, A.hi))
        ka = 3
    elseif ia == 1 && ja == 2 
        if A.hi 
            Ablk = A.G[1:s, :]*A.H[s+1:n, :]'
            ka = 3
        else 
            Ablk = HierarchicalMatrices.LowRankMatrix(zeros(T, s, 1), Diagonal(zeros(T, 1)), zeros(T, n - s, 1))
            ka = 2
        end
        
    elseif ia == 2 && ja == 1 
        if A.hi 
            Ablk = HierarchicalMatrices.LowRankMatrix(zeros(T, n - s, 1), Diagonal(zeros(T, 1)), zeros(T, s, 1))
            ka = 2
        else 
            Ablk = A.G[s+1:n, :]*A.H[1:s, :]'
            ka = 3
        end  
    elseif ia == 2 && ja == 2 
        Ablk = QuasiseparableTriangular(A.G[s+1:n, :], A.H[s+1:n, :], A.r, n - s, A.hi)
        ka = 1
    end

    #Ablk = getblock(A, ia, ja)

    #T = promote_type(T1, T2)

    if ka == 0 || kb == 0
        return HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
    elseif ka == 1
        if kb == 1
            return qhmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return qhmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            return qhmul(Ablk, B.Matrixblocks[ib, jb])
        end
    elseif ka == 2
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    elseif ka == 3
        if ia == 2 && ja == 1 && ib == 1 && jb == 2 
            
            if kb == 2  
                return Ablk*B.LowRankMatrixblocks[1, 2]
            elseif kb == 3 
                return HierarchicalMatrices.LowRankMatrix(Ablk, Diagonal(ones(T, s)), B.Matrixblocks[1, 2]') 
            end 
        end 

        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            Bblk = B.LowRankMatrixblocks[ib, jb]
            return Ablk*Bblk
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end
    end
end

#function hq_block_mult()

function qhmul(A::SobolevHierarchicalMatrix{T}, B::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT}
    return hierarchicaladjoint(qhmul(quasiseparableadjoint(B), hierarchicaladjoint(A)))
end

function qhmul(A::QuasiseparableTriangular{T, GT, HT}, B::SobolevHierarchicalMatrix{T}) where {T, GT, HT} 
    #W = B.A 
    s = B.s 
    n = B.n

    #@assert HierarchicalMatrices.blocksize(W) == (2, 2)

    @assert blocksize(B) == (2,2)
    @assert size(A) == size(B)
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(T, 2, 2)

    D111 = qh_block_mult(A,1,1,B,1,1)
    D112 = qh_block_mult(A,1,2,B,2,1)
    #println("(1, 2) block")
    D121 = qh_block_mult(A,1,1,B,1,2)
    D122 = qh_block_mult(A,1,2,B,2,2)
    #println("(2, 1) block")
    #D212 is erroneously 256x256 for some reason
    D211 = qh_block_mult(A,2,1,B,1,1)
    D212 = qh_block_mult(A,2,2,B,2,1)
    #println("(2, 2) block")
    D221 = qh_block_mult(A,2,1,B,1,2)
    D222 = qh_block_mult(A,2,2,B,2,2)

    C11 = hadd(D111, D112)
    C12 = hadd(D121, D122)
    C21 = hadd(D211, D212)
    C22 = hadd(D221, D222)

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21
    C[Block(2), Block(2)] = C22


    return SobolevHierarchicalMatrix(C, s, n)
end

function qhmul(A::QuasiseparableTriangular{T, GT, HT}, B::HierarchicalMatrix{T}) where {T, GT, HT} 
    @assert HierarchicalMatrices.blocksize(B) == (2,2)
    @assert size(A) == HierarchicalMatrices.size(B)
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(T, 2, 2)

    D111 = qh_block_mult(A,1,1,B,1,1)
    D112 = qh_block_mult(A,1,2,B,2,1)
    #println("(1, 2) block")
    D121 = qh_block_mult(A,1,1,B,1,2)
    D122 = qh_block_mult(A,1,2,B,2,2)
    #println("(2, 1) block")
    D211 = qh_block_mult(A,2,1,B,1,1)
    D212 = qh_block_mult(A,2,2,B,2,1)
    #println("(2, 2) block")
    D221 = qh_block_mult(A,2,1,B,1,2)
    D222 = qh_block_mult(A,2,2,B,2,2)

    C11 = hadd(D111, D112)
    C12 = hadd(D121, D122)
    C21 = hadd(D211, D212)
    C22 = hadd(D221, D222)

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21
    C[Block(2), Block(2)] = C22

    return C
end 

function qhmul(A::QuasiseparableTriangular{T, GT, HT}, L::HierarchicalMatrices.LowRankMatrix{T}) where {T, GT, HT}
    n = A.n 
    r = Base.size(L.U, 2)
    U1 = zeros(T, n, r)
    for j in 1:r 
        U1[:, j] = qmatvec(A, L.U[:, j])
    end

    return HierarchicalMatrices.LowRankMatrix(U1, L.Σ, L.V)
end

function qhmul(A::QuasiseparableTriangular{T, GT, HT}, B::Matrix{T}) where {T, GT, HT} 
    n = A.n
    r = Base.size(B, 2)

    C = zeros(T, n, r)
    for j in 1:r
        C[:, j] = qmatvec(A, B[:, j])
    end 

    return C
end

function qhmul(A::HierarchicalMatrix{T}, B::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT}
    return hierarchicaladjoint(qhmul(quasiseparableadjoint(B), hierarchicaladjoint(A)))
end

function qhmul(A::HierarchicalMatrices.LowRankMatrix{T}, B::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT}
    return hierarchicaladjoint(qhmul(quasiseparableadjoint(B), hierarchicaladjoint(A)))
end

function qhmul(A::Matrix{T}, B::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT}
    return hierarchicaladjoint(qhmul(quasiseparableadjoint(B), A'))
end

function qhmul(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, B::SobolevHierarchicalMatrix{T, AT}) where {T, AT<:AbstractHierarchicalMatrix{T}, GT, HT, UT, VT} 
    @assert A.n == B.n 
    @assert HierarchicalMatrices.blocksize(B.A) == (2,2)
    @assert size(A) == HierarchicalMatrices.size(B.A)

    #B = B.A 
    s = B.s 
    n = B.n 

    G = A.G 
    H = A.H 
    D = A.D 
    U = A.U 
    V = A.V 

    C = HierarchicalMatrix(T, 2, 2)

    if A.r2 == 0 
        C11 = qh_block_mult(A,1,1,B,1,1)
        C12 = qh_block_mult(A,1,1,B,1,2)
    else 
        C11 = hadd(qh_block_mult(A,1,1,B,1,1), qh_block_mult(A,1,2,B,2,1))
        C12 = hadd(qh_block_mult(A,1,1,B,1,2), qh_block_mult(A,1,2,B,2,2))
    end 

    if A.r1 == 0 
        C21 = qh_block_mult(A,2,2,B,2,1) 
        C22 = qh_block_mult(A,2,2,B,2,2)
    else 
        C21 = hadd(qh_block_mult(A,2,1,B,1,1), qh_block_mult(A,2,2,B,2,1))
        C22 = hadd(qh_block_mult(A,2,1,B,1,2), qh_block_mult(A,2,2,B,2,2))
    end 

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21 
    C[Block(2), Block(2)] = C22
    #println("Final matrix product:")
    #display(C)

    return SobolevHierarchicalMatrix(C, s, n)
end

function qhmul(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, B::HierarchicalMatrix{T}) where {T, GT, HT, UT, VT} 
    println("60")
    @assert HierarchicalMatrices.blocksize(B) == (2,2)
    @assert size(A) == HierarchicalMatrices.size(B)
    @assert size(A, 1) == size(A, 2)
    @assert size(A, 2) == HierarchicalMatrices.size(B, 1)
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(T, 2, 2)

    if A.r2 == 0 
        C11 = qh_block_mult(A,1,1,B,1,1)
        C12 = qh_block_mult(A,1,1,B,1,2)
    else 
        C11 = hadd(qh_block_mult(A,1,1,B,1,1), qh_block_mult(A,1,2,B,2,1))
        C12 = hadd(qh_block_mult(A,1,1,B,1,2), qh_block_mult(A,1,2,B,2,2))
    end 

    if A.r1 == 0 
        C21 = qh_block_mult(A,2,2,B,2,1) 
        C22 = qh_block_mult(A,2,2,B,2,2)
    else 
        C21 = hadd(qh_block_mult(A,2,1,B,1,1), qh_block_mult(A,2,2,B,2,1))
        C22 = hadd(qh_block_mult(A,2,1,B,1,2), qh_block_mult(A,2,2,B,2,2))
    end 

    #D111 = qh_block_mult(A,1,1,B,1,1)
    #D112 = qh_block_mult(A,1,2,B,2,1)
    #println("(1, 2) block")
    #D121 = qh_block_mult(A,1,1,B,1,2)
    #D122 = qh_block_mult(A,1,2,B,2,2)
    #println("(2, 1) block")
    #D211 = qh_block_mult(A,2,1,B,1,1)
    #D212 = qh_block_mult(A,2,2,B,2,1)
    #println("(2, 2) block")
    #D221 = qh_block_mult(A,2,1,B,1,2)
    #D222 = qh_block_mult(A,2,2,B,2,2)

    #C11 = hadd(D111, D112)
    # println("(1, 1) block")
    # display(C11)
    #C12 = hadd(D121, D122)
    # println("(1, 2) block")
    # display(C12)
    #C21 = hadd(D211, D212)
    # println("(2, 1) block")
    # display(C21)
    #C22 = hadd(D221, D222)
    # println("(2, 2) block")
    # display(C22)

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21
    C[Block(2), Block(2)] = C22

    return C
end 

function qhmul(A::SobolevHierarchicalMatrix{T, AT}, B::QuasiseparableMatrix{T, GT, HT, UT, VT}) where {T, AT<:AbstractHierarchicalMatrix{T}, GT, HT, UT, VT} 
    return hierarchicaladjoint(qhmul(quasiseparableadjoint(B), hierarchicaladjoint(A)))
end

function qhmul(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, L::HierarchicalMatrices.LowRankMatrix{T}) where {T, GT, HT, UT, VT} 
    n = A.n 
    r = Base.size(L.U, 2)
    U1 = zeros(T, n, r)
    for j in 1:r 
        U1[:, j] = qmatvec(A, L.U[:, j])
    end

    return HierarchicalMatrices.LowRankMatrix(U1, L.Σ, L.V)
end 

function qhmul(A::QuasiseparableMatrix{T, GT, HT, UT, VT}, B::Matrix{T}) where {T, GT, HT, UT, VT} 
    n = A.n
    @assert Base.size(B, 1) == n
    r = Base.size(B, 2)
    C = zeros(T, n, r)
    for j in 1:r 
        C[:, j] = qmatvec(A, B[:, j])
    end 

    return C
end

function test() 
    A = QuasiseparableMatrix(rand(Float64, 260, 4), rand(Float64, 260, 4), Diagonal(rand(Float64, 260)), rand(Float64, 260, 4), rand(Float64, 260, 4), 4, 4, 260, true)
    B = rand(Float64, 260, 20) 
    v = rand(Float64, 260)
    #quasiseparable-dense multiplication is correct
    display(qhmul(A, B))
    display(Matrix(A)*B)
    #so is the quasiseparable-vector product
    display(qmatvec(A, v))
    display(Matrix(A)*v)

    U = rand(Float64, 260, 4) 
    V = rand(Float64, 260, 4) 

    L = HierarchicalMatrices.LowRankMatrix(U, Diagonal(ones(Float64, 4)), V)
    display(qhmul(A, L))

    display(Matrix(A)*L)

    return qhmul(A, L) - Matrix(A)*L
end
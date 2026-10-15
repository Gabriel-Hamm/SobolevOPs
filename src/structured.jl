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
function hierarchicaladjoint(A::HierarchicalMatrices.LowRankMatrix{T}) where T 
    return HierarchicalMatrices.LowRankMatrix(A.V, A.Σ, A.U) 
end

function hierarchicaladjoint(A::HierarchicalMatrix{T}) where T 
    B = HierarchicalMatrix(T, 2, 2)

    k = zeros(Int, 2, 2)
     
    for i in 1:2
        for j in 1:2
            k[i, j] = A.assigned[i, j]
            B.assigned[i, j] = k[j, i]
        end
    end
    
    #display(k)

    for i in 1:2
        for j in 1:2
            if k[j, i] == 1
                B.HierarchicalMatrixblocks[i, j] = hierarchicaladjoint(A.HierarchicalMatrixblocks[j, i])
                B[Block(i), Block(j)] = B.HierarchicalMatrixblocks[i, j]
            elseif k[j, i] == 2
                B.LowRankMatrixblocks[i, j] = hierarchicaladjoint(A.LowRankMatrixblocks[j, i])
                B[Block(i), Block(j)] = B.LowRankMatrixblocks[i, j]
                #display(HierarchicalMatrices.size(B.LowRankMatrixblocks[i, j].Σ))
            elseif k[j, i] == 3
                #println("Dense")
                B.Matrixblocks[i, j] = Base.adjoint(A.Matrixblocks[j, i])
                B[Block(i), Block(j)] = B.Matrixblocks[i, j]
            else
                #println(stderr, "ALERT!")
            end
        end
    end

    return B
end

function hierarchicaladjoint(A::SobolevHierarchicalMatrix{T}) where T 
    s = A.s 
    n = A.n 
    M = A.A

    B = hierarchicaladjoint(M) 

    return SobolevHierarchicalMatrix(B, s, n)
end

function sanitize!(A::HierarchicalMatrix{T}) where T 
    @assert blocksize(A) == (2, 2)
    n = HierarchicalMatrices.size(A, 1)
    k = n >> 1

    K = A.assigned

    if K[1, 1] == 1 
        sanitize!(A.HierarchicalMatrixblocks[1, 1])
    end 

    if K[1, 2] == 2
        Ablk = A.LowRankMatrixblocks[1, 2]
        if length(Ablk.Σ) == 0
            A[Block(1), Block(2)] = HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1)) 
        end
    end

    if K[2, 1] == 2
        Ablk = A.LowRankMatrixblocks[2, 1]
        if length(Ablk.Σ) == 0
            A[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1)) 
        end
    end

    if K[2, 2] == 1 
        sanitize!(A.HierarchicalMatrixblocks[2, 2])
    end   
end

function block_mult(A::HierarchicalMatrix{T1}, ia::Int, ja::Int,
                    B::HierarchicalMatrix{T2}, ib::Int, jb::Int) where {T1,T2}
    ka = A.assigned[ia, ja]  
    kb = B.assigned[ib, jb]
    m = HierarchicalMatrices.size(A, 1)
    #display(m)
    #display(HierarchicalMatrices.size(B))
    k = m >> 1

    T = promote_type(T1, T2)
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
        Ablk = A.HierarchicalMatrixblocks[ia, ja]
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return hmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end

    elseif ka == 2
        Ablk = A.LowRankMatrixblocks[ia, ja]
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end

    elseif ka == 3
        Ablk = A.Matrixblocks[ia, ja]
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

function rect_block_mult(A::HierarchicalMatrix{T}, ia::Int, ja::Int, B::Matrix{T}, ib::Int) where T
    @assert HierarchicalMatrices.size(A, 2) == Base.size(B, 1)

    ka = A.assigned[ia, ja]

    n = HierarchicalMatrices.size(A, 2)
    r = Base.size(B, 2)
    k = n >> 1 

    if ib == 1 
        Bblk = B[1:k, :]
    elseif ib == 2 
        Bblk = B[(k + 1):n, :]
    end

    if ka == 1
        Ablk = A.HierarchicalMatrixblocks[ia, ja]
    elseif ka == 2
        Ablk = A.LowRankMatrixblocks[ia, ja]
    elseif ka == 3
        Ablk = A.Matrixblocks[ia, ja]
    end

    return hmul(Ablk, Bblk)
end

function rect_block_mult(A::Matrix{T}, ja::Int, B::HierarchicalMatrix{T}, ib::Int, jb::Int) where T
    @assert Base.size(A, 2) == HierarchicalMatrices.size(B, 1)

    kb = B.assigned[ib, jb]

    n = HierarchicalMatrices.size(B, 1)
    r = Base.size(A, 1)
    k = n >> 1 

    if ja == 1 
        Ablk = A[:, 1:k]
    elseif ja == 2 
        Ablk = A[:, (k + 1):n]
    end

    if kb == 1
        Bblk = B.HierarchicalMatrixblocks[ib, jb]
    elseif kb == 2
        Bblk = B.LowRankMatrixblocks[ib, jb]
    elseif kb == 3
        Bblk = B.Matrixblocks[ib, jb]
    end

    return hmul(Ablk, Bblk)
end

function block_mult(M1::SobolevHierarchicalMatrix{T1, AT1}, ia::Int, ja::Int, M2::SobolevHierarchicalMatrix{T2, AT2}, ib::Int, jb::Int) where {T1, T2, AT1, AT2}
    @assert M1.s == M2.s 
    @assert M1.n == M2.n

    s = M1.s 
    n = M1.n
    A = M1.A 
    B = M2.A

    ka = A.assigned[ia, ja]  
    kb = B.assigned[ib, jb]
    m = HierarchicalMatrices.size(A, 1)
    #display(m)
    #display(HierarchicalMatrices.size(B))
    

    T = promote_type(T1, T2)
    #println("")
    #println("block_mult")
    #println((ia, ja, ib, jb, ka, kb))
    #println(ja)
    #println(ib)
    #println(jb)
    #println(ka)
    #println(kb)
    #println("")
    #println(Base.size(A))
    #println(Base.size(B))

    if ka == 0 || kb == 0
        if ia == 1 && ja == 1 
            return HierarchicalMatrices.LowRankMatrix(zeros(T,s,1), Diagonal(zeros(T,1)), zeros(T, s, 1))
        elseif ia == 1 && ja == 2 
            return HierarchicalMatrices.LowRankMatrix(zeros(T,s,1), Diagonal(zeros(T,1)), zeros(T, n - s, 1))
        elseif ia == 2 && ja == 1 
            return HierarchicalMatrices.LowRankMatrix(zeros(T,n - s,1), Diagonal(zeros(T,1)), zeros(T, s, 1))
        else  
            return HierarchicalMatrices.LowRankMatrix(zeros(T,n - s,1), Diagonal(zeros(T,1)), zeros(T, n - s, 1)) 
        end
    elseif ka == 1
        Ablk = A.HierarchicalMatrixblocks[ia, ja]
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2

            return hmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            return hmul(Ablk, B.Matrixblocks[ib, jb])
        end

    elseif ka == 2
        Ablk = A.LowRankMatrixblocks[ia, ja]
        if kb == 1
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            return Ablk*B.Matrixblocks[ib, jb]
        end

    elseif ka == 3
        Ablk = A.Matrixblocks[ia, ja]
        if kb == 1
            Bblk = B.HierarchicalMatrixblocks[ib, jb]
            return hmul(Ablk, Bblk)
        elseif kb == 2
            Bblk = B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            if ia == 2 && ja == 1 && ib == 1 && jb == 2 
                return HierarchicalMatrices.LowRankMatrix(A.Matrixblocks[2, 1], Diagonal(ones(T, s)), (B.Matrixblocks[1, 2])')
            end
            Bblk = B.Matrixblocks[ib, jb]   
        end
        #display(Base.size(Ablk))
        #display(Base.size(Bblk))
        return Ablk*Bblk
    end
end
#it seems like this is wrong somehow
#... but how do we fix it?
#and why doesn't this kludge fix everything?
function hmul(A::HierarchicalMatrix{T}, L::HierarchicalMatrices.LowRankMatrix{T}) where T
    #println("hmul(H, L)")
    #L = UΣV^T
    #AU = QR
    #... is this multiplication wrong?
    #println("Displaying multiplication")
    #display(Matrix(A)*L.U)
    #display(A*(L.U))
    #display(L.U)
    #display(hmul(A, L.U))
    #display(HierarchicalMatrices.size(A))
    #display(Base.size(L))
    QRU = qr!(hmul(A, L.U))
    #RΣ = U_1Σ_1V_1^T
    #AUΣ = QU_1Σ_1V_1^T
    #AL = QU_1Σ_1V_1^⊤V^T
    SVD = svd!(QRU.R*L.Σ)
    #display(SVD.S)
    r = HierarchicalMatrices.getrank(SVD.S)
    #print("r =")
    #println(r)

    if r == 0 
        m = HierarchicalMatrices.size(A, 1)
        n = Base.size(L, 2)
        return HierarchicalMatrices.LowRankMatrix(zeros(T, m, 1), Diagonal(zeros(T, 1)), zeros(T, n, 1))
    end

    return HierarchicalMatrices.LowRankMatrix((QRU.Q*SVD.U)[:,1:r], Diagonal(SVD.S[1:r]), (L.V*SVD.V)[:,1:r])
end

function hmul(L::HierarchicalMatrices.LowRankMatrix{T}, A::HierarchicalMatrix{T}) where T 
    #println("LH")
    #display(Base.size(L))
    #display(HierarchicalMatrices.size(A))
    M = hmul(hierarchicaladjoint(A), HierarchicalMatrices.LowRankMatrix(L.V, L.Σ, L.U))

    return HierarchicalMatrices.LowRankMatrix(M.V, M.Σ, M.U)
end
#hmul appears to work in the H-H case
#... when there aren't zero blocks
function hmul(A::HierarchicalMatrix{T1}, B::HierarchicalMatrix{T2}) where {T1, T2}
    #println("HH") 
    #display(HierarchicalMatrices.size(A))
    #display(HierarchicalMatrices.size(B))
    @assert HierarchicalMatrices.blocksize(A) == HierarchicalMatrices.blocksize(B) == (2,2)
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(promote_type(T1, T2), 2, 2)
    #something isn't right with block_mult - is it still using dense matrix addition?

    #display(HierarchicalMatrices.size(A))

    # display(A.assigned) 
    # display(B.assigned)
    # println(HierarchicalMatrices.size(A))
    #println("(1, 1) block")
    D111 = block_mult(A,1,1,B,1,1)
    D112 = block_mult(A,1,2,B,2,1)
    #println("(1, 2) block")
    D121 = block_mult(A,1,1,B,1,2)
    D122 = block_mult(A,1,2,B,2,2)
    #println("(2, 1) block")
    D211 = block_mult(A,2,1,B,1,1)
    D212 = block_mult(A,2,2,B,2,1)
    #println("(2, 2) block")
    D221 = block_mult(A,2,1,B,1,2)
    D222 = block_mult(A,2,2,B,2,2)

    # if typeof(D112) == HierarchicalMatrices.LowRankMatrix{T}
    #     display(D112.U)
    # end
    # if typeof(D122) == HierarchicalMatrices.LowRankMatrix{T}
    #     display(D122.U)
    # end
    # if typeof(D212) == HierarchicalMatrices.LowRankMatrix{T}
    #     display(D212.U)
    # end
    # if typeof(D222) == HierarchicalMatrices.LowRankMatrix{T}
    #     display(D222.U)
    # end
    C11 = hadd(D111, D112)
    #println("1")
    C12 = hadd(D121, D122)
    #println("2")
    C21 = hadd(D211, D212)
    #println("3")
    C22 = hadd(D221, D222)
    #println("4")

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21
    C[Block(2), Block(2)] = C22

    return C
end
#HODLR multiplication
# function hmul(A::HierarchicalMatrix{T}, B::Matrix{T}) where T 
#     #println("HD")
#     if HierarchicalMatrices.size(A) == Base.size(B)
#         return A*B 
#     else 
#         #if Base.size(B) == (n, r)
#         n = HierarchicalMatrices.size(A, 1)
#         r = Base.size(B, 2)
#         k = n >> 1

#         C = zeros(T, n, r)

#         #println("rect_block_mult triggered")

#         D11 = rect_block_mult(A, 1, 1, B, 1)
#         D12 = rect_block_mult(A, 1, 2, B, 2)
#         D21 = rect_block_mult(A, 2, 1, B, 1) 
#         D22 = rect_block_mult(A, 2, 2, B, 2)
#         #println("D11")
#         #display(D11)
#         #println("D12")
#         #display(D12)
#         #println("D21")
#         #display(D21)
#         #println("D22")
#         #display(D22)

#         C1 = D11 + D12
#         C2 = D21 + D22

#         C[1:k, :] = C1 
#         C[(k + 1):n, :] = C2

#         return C
#     end
# end

# function hmul(A::Matrix{T}, B::HierarchicalMatrix{T}) where T 
#     println("Check 2")
#     #println("DH")
#     #display(Base.size(A))
#     #display(HierarchicalMatrices.size(B))
#     if Base.size(A) == HierarchicalMatrices.size(B)
#         return A*B 
#     else 
#         #if Base.size(B) == (n, r)
#         n = HierarchicalMatrices.size(B, 1)
#         r = Base.size(A, 1)
#         k = n >> 1

#         C = zeros(T, r, n)

#         C1 = rect_block_mult(A, 1, B, 1, 1) + rect_block_mult(A, 2, B, 2, 1)
#         C2 = rect_block_mult(A, 1, B, 1, 2) + rect_block_mult(A, 2, B, 2, 2)

#         C[:, 1:k] = C1 
#         C[:, (k + 1):n] = C2

#         return C
#     end
# end

function hmul(A::HierarchicalMatrix{T}, x::Vector{T}) where T 
    return A*x
end 

# function hmul(A::Matrix{T}, B::HierarchicalMatrix{T}) where T 
#     return Matrix(Base.adjoint(hmul(hierarchicaladjoint(B), A')))
# end

function hmul(A::HierarchicalMatrices.LowRankMatrix{T}, B::Matrix{T}) where T 
    #println("LM")
    return A*B
end

function hmul(A::Matrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    return A*B
end

function hmul(A::Matrix{T}, B::Matrix{T}) where T 
    #println("DD")
    #display(Base.size(A))
    #display(Base.size(B))
    return A*B 
end
#the last block_mult and last hadd are really slow here - why is that?
#for left-multiplying by DTT^T, the (2, 1) block is wrong, but why? - fixed 
#for right-multiplying by DTT, the (1, 2) block is wrong
#
function hmul(S1::SobolevHierarchicalMatrix{T1, AT1}, S2::SobolevHierarchicalMatrix{T2, AT2}) where {T1, T2, AT1, AT2}
    #println("Sobolev-HH") 

    A = S1.A 
    B = S2.A
    s = S1.s
    n = S1.n

    #display(T1)
    #display(T2)

    #display(A.assigned)
    #display(B.assigned)
    
    #display(HierarchicalMatrices.size(A))
    #display(HierarchicalMatrices.size(B))
    @assert HierarchicalMatrices.blocksize(A) == HierarchicalMatrices.blocksize(B) == (2,2)
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(promote_type(T1, T2), 2, 2)
    #something isn't right with block_mult - is it still using dense matrix addition?

    #display(HierarchicalMatrices.size(A))

    #display(A.assigned) 
    #display(B.assigned)
    # println(HierarchicalMatrices.size(A))
    #println("(1, 1) block")
    D111 = block_mult(S1,1,1,S2,1,1)
    #println("Part 2")
    D112 = block_mult(S1,1,2,S2,2,1)
    #println("(1, 2) block")
    #so one of these is wrong... but which one is it?
    #most likely the second one
    D121 = block_mult(S1,1,1,S2,1,2)
    #display(D121)
    D122 = block_mult(S1,1,2,S2,2,2)
    #display(D122)
    #println("(2, 1) block")
    D211 = block_mult(S1,2,1,S2,1,1)
    #display(D211)
    #println("Part 2")
    #this block is wrong, but why?
    D212 = block_mult(S1,2,2,S2,2,1)
    #display(D212)
    #println("(2, 2) block")
    D221 = block_mult(S1,2,1,S2,1,2)
    D222 = block_mult(S1,2,2,S2,2,2)

    C11 = hadd(D111, D112)
    #println("1")
    C12 = hadd(D121, D122)
    #println("2")
    C21 = hadd(D211, D212)
    #println("3")
    C22 = hadd(D221, D222)
    #println("4")

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21
    C[Block(2), Block(2)] = C22

    #println("Recurse up")

    return SobolevHierarchicalMatrix(C, s, n)
end

function hmul(A::SobolevHierarchicalMatrix{T, AT}, B::Matrix{T}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    @assert Base.size(B, 1) > Base.size(B, 2) 
    @assert Base.size(B, 1) == A.n 

    n = Base.size(B, 1) 
    r = Base.size(B, 2) 
    s = A.s

    C = zeros(T, n, r) 

    
    M = A.A
    ka = M.assigned

    if ka[1, 2] == 2 
        C[1:s, :] = M.Matrixblocks[1, 1]*B[1:s, :] + M.LowRankMatrixblocks[1, 2]*B[s+1:n, :] 
    elseif ka[1, 2] == 3 
        C[1:s, :] = M.Matrixblocks[1, 1]*B[1:s, :] + M.Matrixblocks[1, 2]*B[s+1:n, :] 
    end 

    if ka[2, 1] == 2 
        C[s+1:n, :] = M.LowRankMatrixblocks[2, 1]*B[1:s, :] + hmul(M.HierarchicalMatrixblocks[2, 2], B[s+1:n, :])
    elseif ka[2, 1] == 3 
        C[s+1:n, :] = M.Matrixblocks[2, 1]*B[1:s, :] + hmul(M.HierarchicalMatrixblocks[2, 2], B[s+1:n, :])
    end
    
    return C
end

function hmul(A::SobolevHierarchicalMatrix{T, AT}, D::Diagonal{T, Vector{T}}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    #scale each column by the diagonal entries - this involves some work 
    B = A.A

    @assert HierarchicalMatrices.size(B) == Base.size(D) 

   
    s = A.s 
    n = A.n

    C = HierarchicalMatrix(T, 2, 2) 

    C11 = block_mult(A, D, 1, 1)
    C12 = block_mult(A, D, 1, 2)
    C21 = block_mult(A, D, 2, 1)
    C22 = block_mult(A, D, 2, 2)

    C[Block(1), Block(1)] = C11 
    C[Block(1), Block(2)] = C12 
    C[Block(2), Block(1)] = C21 
    C[Block(2), Block(2)] = C22 

    return SobolevHierarchicalMatrix(C, s, n)
end

function hmul(A::HierarchicalMatrix{T}, D::Diagonal{T, Vector{T}}) where T 
    #scale each column by the diagonal entries - this involves some work 
    @assert HierarchicalMatrices.size(A) == Base.size(D) 
    @assert HierarchicalMatrices.blocksize(A) == (2, 2)

    C = HierarchicalMatrix(T, 2, 2) 

    C11 = block_mult(A, D, 1, 1)
    C12 = block_mult(A, D, 1, 2)
    C21 = block_mult(A, D, 2, 1)
    C22 = block_mult(A, D, 2, 2)

    #display(C11)
    #display(C12)
    #display(C21)
    #display(C22)

    C[Block(1), Block(1)] = C11 
    C[Block(1), Block(2)] = C12 
    C[Block(2), Block(1)] = C21 
    C[Block(2), Block(2)] = C22 

    return C
end
#incomplete - work on this more today
function block_mult(A::SobolevHierarchicalMatrix{T, AT}, D::Diagonal{T, Vector{T}}, i::Int, j::Int) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    B = A.A 
    s = A.s 
    n = A.n 
    v = D.diag

    ka = B.assigned[i, j] 
    #display(B.assigned)
    #display(HierarchicalMatrices.size(B))

    if ka == 1 
        @assert i == j
        if j == 1 
            return hmul(B.HierarchicalMatrixblocks[i, j], Diagonal(v[1:s]))
        elseif j == 2 
            return hmul(B.HierarchicalMatrixblocks[i, j], Diagonal(v[s+1:n]))
        end
    elseif ka == 2 
        @assert i != j

        if j == 1 
            return B.LowRankMatrixblocks[i, j]*Diagonal(v[1:s])
        elseif j == 2 
            return B.LowRankMatrixblocks[i, j]*Diagonal(v[s+1:n])
        end
    elseif ka == 3 
        if j == 1 
            return B.Matrixblocks[i, j]*Diagonal(v[1:s])
        elseif j == 2 
            return B.Matrixblocks[i, j]*Diagonal(v[s+1:n])
        end
    end
end

function block_mult(A::HierarchicalMatrix{T}, D::Diagonal{T, Vector{T}}, i::Int, j::Int) where T 
    n = HierarchicalMatrices.size(A, 1) 
    k = n >> 1
    v = D.diag

    @assert HierarchicalMatrices.size(A) == Base.size(D)

    ka = A.assigned[i, j] 
    #display(A.assigned)
    #display(HierarchicalMatrices.size(A))

    if ka == 0
        if i == 1
            a = k
        else 
            a = n - k
        end 

        if j == 1 
            b = k
        else 
            b = n - k
        end
        return HierarchicalMatrices.LowRankMatrix(zeros(T, a, 1), Diagonal(zeros(T, 1)), zeros(T, b, 1))
    elseif ka == 1 
        @assert i == j
        if j == 1 
            return hmul(A.HierarchicalMatrixblocks[i, j], Diagonal(v[1:k]))
        elseif j == 2 
            return hmul(A.HierarchicalMatrixblocks[i, j], Diagonal(v[k+1:n]))
        end
    elseif ka == 2 
        @assert i != j

        if j == 1 
            return A.LowRankMatrixblocks[i, j]*Diagonal(v[1:k])
        elseif j == 2 
            return A.LowRankMatrixblocks[i, j]*Diagonal(v[k+1:n])
        end
    elseif ka == 3 
        if j == 1 
            return A.Matrixblocks[i, j]*Diagonal(v[1:k])
        elseif j == 2 
            return A.Matrixblocks[i, j]*Diagonal(v[k+1:n])
        end
    end
end

function hmul(D::Diagonal{T, Vector{T}}, A::SobolevHierarchicalMatrix{T, AT}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    #scale each column by the diagonal entries - this involves some work 
    B = A.A

    @assert HierarchicalMatrices.size(B) == Base.size(D) 

     
    s = A.s 
    n = A.n

    C = HierarchicalMatrix(T, 2, 2) 

    C11 = block_mult(D, A, 1, 1)
    C12 = block_mult(D, A, 1, 2)
    C21 = block_mult(D, A, 2, 1)
    C22 = block_mult(D, A, 2, 2)

    C[Block(1), Block(1)] = C11 
    C[Block(1), Block(2)] = C12 
    C[Block(2), Block(1)] = C21 
    C[Block(2), Block(2)] = C22 

    return SobolevHierarchicalMatrix(C, s, n)
end

function hmul(D::Diagonal{T, Vector{T}}, A::HierarchicalMatrix{T}) where T
    #scale each column by the diagonal entries - this involves some work 
    @assert HierarchicalMatrices.size(A) == Base.size(D) 

    C = HierarchicalMatrix(T, 2, 2) 

    C11 = block_mult(D, A, 1, 1)
    C12 = block_mult(D, A, 1, 2)
    C21 = block_mult(D, A, 2, 1)
    C22 = block_mult(D, A, 2, 2)

    C[Block(1), Block(1)] = C11 
    C[Block(1), Block(2)] = C12 
    C[Block(2), Block(1)] = C21 
    C[Block(2), Block(2)] = C22 

    return C
end

function block_mult(D::Diagonal{T, Vector{T}}, A::SobolevHierarchicalMatrix{T, AT}, i::Int, j::Int) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    B = A.A 
    s = A.s 
    n = A.n 
    v = D.diag

    ka = B.assigned[i, j] 

    if ka == 1 
        @assert i == j
        if i == 1 
            return hmul(Diagonal(v[1:s]), B.HierarchicalMatrixblocks[i, j])
        elseif i == 2 
            return hmul(Diagonal(v[s+1:n]), B.HierarchicalMatrixblocks[i, j])
        end
    elseif ka == 2 
        @assert i != j

        if i == 1 
            return Diagonal(v[1:s])*B.LowRankMatrixblocks[i, j]
        elseif i == 2 
            return Diagonal(v[s+1:n])*B.LowRankMatrixblocks[i, j]
        end
    elseif ka == 3 
        if i == 1 
            return Diagonal(v[1:s])*B.Matrixblocks[i, j]
        elseif i == 2 
            return Diagonal(v[s+1:n])*B.Matrixblocks[i, j]
        end
    end
end

function block_mult(D::Diagonal{T, Vector{T}}, A::HierarchicalMatrix{T}, i::Int, j::Int) where T  
    n = HierarchicalMatrices.size(A, 1) 
    k = n >> 1
    v = D.diag

    @assert HierarchicalMatrices.size(A) == Base.size(D)

    ka = A.assigned[i, j] 

    if ka == 1 
        @assert i == j
        if i == 1 
            return hmul(Diagonal(v[1:k]), A.HierarchicalMatrixblocks[i, j])
        elseif i == 2 
            return hmul(Diagonal(v[k+1:n]), A.HierarchicalMatrixblocks[i, j])
        end
    elseif ka == 2 
        @assert i != j

        if i == 1 
            return Diagonal(v[1:k])*A.LowRankMatrixblocks[i, j]
        elseif i == 2 
            return Diagonal(v[k+1:n])*A.LowRankMatrixblocks[i, j]
        end
    elseif ka == 3 
        if i == 1 
            return Diagonal(v[1:k])*A.Matrixblocks[i, j]
        elseif i == 2 
            return Diagonal(v[k+1:n])*A.Matrixblocks[i, j]
        end
    end
end



function hmatvec(A::SobolevHierarchicalMatrix{T, AT}, x::Vector{T}) where {T, AT<:AbstractHierarchicalMatrix{T}}
    @assert Base.length(x) == A.n 

    n = A.n 
    s = A.s

    C = zeros(T, n) 

    
    M = A.A
    ka = M.assigned

    if ka[1, 2] == 2 
        C[1:s] = M.Matrixblocks[1, 1]*x[1:s] + M.LowRankMatrixblocks[1, 2]*x[s+1:n] 
    elseif ka[1, 2] == 3 
        C[1:s] = M.Matrixblocks[1, 1]*x[1:s] + M.Matrixblocks[1, 2]*x[s+1:n] 
    end 

    if ka[2, 1] == 2 
        C[s+1:n] = M.LowRankMatrixblocks[2, 1]*x[1:s] + hmatvec(M.HierarchicalMatrixblocks[2, 2], x[s+1:n])
    elseif ka[2, 1] == 3 
        C[s+1:n] = M.Matrixblocks[2, 1]*x[1:s] + hmatvec(M.HierarchicalMatrixblocks[2, 2], x[s+1:n])
    end
    
    return C
end

function hmatvec(A::HierarchicalMatrix{T}, x::Vector{T}) where T 
    @assert Base.length(x) == HierarchicalMatrices.size(A, 1)
    @assert HierarchicalMatrices.size(A, 1) == HierarchicalMatrices.size(A, 2)

    n = HierarchicalMatrices.size(A, 1)
    k = n >> 1

    C = zeros(T, n) 
    ka = A.assigned
    #display(ka)
    
    if ka[1, 1] == 1 
        if ka[1, 2] == 0 
            C[1:k] = hmatvec(A.HierarchicalMatrixblocks[1, 1], x[1:k])
        elseif ka[1, 2] == 2 
            C[1:k] = hmatvec(A.HierarchicalMatrixblocks[1, 1], x[1:k]) + A.LowRankMatrixblocks[1, 2]*x[k+1:n] 
        elseif ka[1, 2] == 3 
            C[1:k] = hmatvec(A.HierarchicalMatrixblocks[1, 1], x[1:k]) + A.Matrixblocks[1, 2]*x[k+1:n]
        end
    elseif ka[1, 1] == 3 
        if ka[1, 2] == 0 
            C[1:k] = A.Matrixblocks[1, 1]*x[1:k]
        elseif ka[1, 2] == 2 
            C[1:k] = A.Matrixblocks[1, 1]*x[1:k] + A.LowRankMatrixblocks[1, 2]*x[k+1:n] 
        elseif ka[1, 2] == 3 
            C[1:k] = A.Matrixblocks[1, 1]*x[1:k] + A.Matrixblocks[1, 2]*x[k+1:n]
        end 
    end  

    if ka[2, 1] == 0 
        if ka[2, 2] == 1 
            C[k+1:n] = hmatvec(A.HierarchicalMatrixblocks[2, 2], x[k+1:n])
        elseif ka[2, 2] == 3 
            C[k+1:n] = A.Matrixblocks[2, 2]*x[k+1:n]
        end
    elseif ka[2, 1] == 2 
        if ka[2, 2] == 1 
            C[k+1:n] = A.LowRankMatrixblocks[2, 1]*x[1:k] + hmatvec(A.HierarchicalMatrixblocks[2, 2], x[k+1:n])
        elseif ka[2, 2] == 3 
            C[k+1:n] = A.LowRankMatrixblocks[2, 1]*x[1:k] + A.Matrixblocks[2, 2]*x[k+1:n]
        end  
    elseif ka[2, 1] == 3 
        if ka[2, 2] == 1 
            C[k+1:n] = A.Matrixblocks[2, 1]*x[1:k] + hmatvec(A.HierarchicalMatrixblocks[2, 2], x[k+1:n])
        elseif ka[2, 2] == 3 
            C[k+1:n] = A.Matrixblocks[2, 1]*x[1:k] + A.Matrixblocks[2, 2]*x[k+1:n]
        end
    end
    
    return C
end





# function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
#     if size(B.U, 2) == 0
#         return A 
#     else 
#         return A + B 
#     end
# end

# function hadd(A::HierarchicalMatrices.LowRankMatrix{T}, B::HierarchicalMatrix{T}) where T 
#     return hadd(B, A)
# end

function hadd(A::Matrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    #println("DL")
    #println(typeof(A))
    if Base.size(B.U) == 0 || (Base.size(B.U) == 1 && abs(B.Σ[1, 1]) < 10*eps(T))
        return A 
    else 
        return A + B 
    end
end 

function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    #println("HL")
    #println(typeof(A))
    if Base.size(B.U) == 0 || (Base.size(B.U) == 1 && abs(B.Σ[1, 1]) < 10*eps(T))
        return A 
    else 
        return A + B 
    end
end 

function hadd(A::HierarchicalMatrices.LowRankMatrix{T}, B::Matrix{T}) where T 
    return hadd(B, A)
end

function hadd(A::HierarchicalMatrices.LowRankMatrix{T}, B::HierarchicalMatrix{T}) where T 
    return hadd(B, A)
end

# function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrix{T}) where T 
#     println("HH")
#     return A + B 
# end

function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrix{T}) where T 
    #println("HH")
    C = HierarchicalMatrix(T, 2, 2)
    #println(HierarchicalMatrices.size(A))
    #println(HierarchicalMatrices.size(B))

    Aa = A.assigned 
    Ba = B.assigned 

    for i in 1:2 
        for j in 1:2 
            ka = Aa[i, j]
            kb = Ba[i, j]
            if ka == 1
                Ablk = A.HierarchicalMatrixblocks[i, j]
            elseif ka == 2 
                Ablk = A.LowRankMatrixblocks[i, j]
            elseif ka == 3
                Ablk = A.Matrixblocks[i, j]
            end

            if kb == 1
                Bblk = B.HierarchicalMatrixblocks[i, j]
            elseif kb == 2 
                Bblk = B.LowRankMatrixblocks[i, j]
            elseif kb == 3
                Bblk = B.Matrixblocks[i, j]
            end

            C[Block(i), Block(j)] = hadd(Ablk, Bblk)
        end 
    end

    return C
end

function hadd(A::SobolevHierarchicalMatrix{T}, B::SobolevHierarchicalMatrix{T}) where T 
    @assert A.s == B.s
    @assert A.n == B.n

    C = hadd(A.A, B.A)

    return SobolevHierarchicalMatrix(C, A.s, A.n)
end

function hadd(A::HierarchicalMatrix{T}, B::Matrix{T}) where T 
    #println("HD")
    return A + B 
end

function hadd(A::Matrix{T}, B::HierarchicalMatrix{T}) where T 
    return hadd(B, A)
end

function hadd(A::Matrix{T}, B::Matrix{T}) where T 
    #println("DD")
    return A + B
end

function hadd(A::HierarchicalMatrices.LowRankMatrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T
    #println("LL")
    if Base.size(A.U, 2) == 0 && Base.size(B.U, 2) == 0
        return HierarchicalMatrices.LowRankMatrix(zeros(T, Base.size(A, 1), 1), Diagonal(zeros(T, 1)), zeros(T, Base.size(A, 1), 1))
    elseif Base.size(B.U, 2) == 0
        return A 
    elseif Base.size(A.U, 2) == 0 
        return B 
    else
        return A + B 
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
#these are stupid: should just do this directly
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
    println("Adjoints:")
    display(quasiseparableadjoint(B))
    display(hierarchicaladjoint(A))
    #display(qhmul(quasiseparableadjoint(B), hierarchicaladjoint(A)))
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
#so there has to be something very wrong with the quasiseparable-hierarchical multiplication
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
    #so is the quasiseparable-low rank product
    display(qhmul(A, L))

    display(Matrix(A)*L)

    return qhmul(A, L) - Matrix(A)*L
end
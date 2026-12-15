#fast moment constructors have been integrated and performance is excellent 
#now we need to generate error and time plots and start deduplicating this spaghetti code
#we also need to talk about conditioning - Sobolev-Gram matrices are going to be very ill-conditioned
using ApproxFun, BandedMatrices, FastTransforms, HierarchicalMatrices, LinearAlgebra, LowRankApprox, Plots, PyPlot

const FTDS = @__DIR__

import HierarchicalMatrices: HierarchicalMatrix
import Base.:*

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
@inline Matrix(W::SobolevHierarchicalMatrix) = Matrix(W.A)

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

# struct SobolevInnerProduct
#     μ::Matrix{Fun} 
#     flag::Matrix{Bool}
#     S::Space

#     function SobolevInnerProduct(μ::Matrix{Fun}, flag::Matrix{Bool}, S::Space)
#         @assert Base.size(μ) == Base.size(flag)

#         new(μ, flag, S)
#     end
# end

function threshold!(A::AbstractArray, ϵ)
    for i in eachindex(A)
        if abs(A[i]) < ϵ A[i] = 0 end
    end
    A
end

function relthreshold!(A::AbstractMatrix, ϵ)
    if abs(A[1, 1]) < ϵ*abs(A[1, 2]) && abs(A[1, 1]) < ϵ*abs(A[2, 1])
        A[1, 1] = 0
    end

    if abs(A[1, n]) < ϵ*abs(A[1, n - 1]) && abs(A[1, n]) < ϵ*abs(A[2, n])
        A[1, n] = 0
    end

    if abs(A[n, 1]) < ϵ*abs(A[n, 2]) && abs(A[n, 1]) < ϵ*abs(A[n - 1, 1])
        A[n, 1] = 0
    end

    if abs(A[n, n]) < ϵ*abs(A[n, n - 1]) && abs(A[n, n]) < ϵ*abs(A[n - 1, n])
        A[n, n] = 0
    end

    for i in 2:(Base.size(A, 1) - 1)
        if abs(A[i, 1]) < ϵ*abs(A[i - 1, 1]) && abs(A[i, 1]) < ϵ*abs(A[i + 1, 1]) && abs(A[i, 1]) < ϵ*abs(A[i, 2])
            A[i, 1] = 0
        end 

        if abs(A[i, n]) < ϵ*abs(A[i - 1, n]) && abs(A[i, 1]) < ϵ*abs(A[i + 1, n]) && abs(A[i, 1]) < ϵ*abs(A[i, n - 1])
            A[i, n] = 0
        end 
    end

    for j in 2:(Base.size(A, 2) - 1)
        if abs(A[1, j]) < ϵ*abs(A[1, j - 1]) && abs(A[1, j]) < ϵ*abs(A[1, j + 1]) && abs(A[1, j]) < ϵ*abs(A[2, j])
            A[1, j] = 0
        end 

        if abs(A[n, j]) < ϵ*abs(A[n, j - 1]) && abs(A[n, j]) < ϵ*abs(A[n, j + 1]) && abs(A[n, j]) < ϵ*abs(A[n - 1, j])
            A[n, j] = 0
        end 
    end

    for i in 2:(Base.size(A, 1) - 1)
        for j in 2:(Base.size(A, 2) - 1)
            if abs(A[i, j]) < ϵ*abs(A[i, j + 1]) && abs(A[i, j]) < ϵ*abs(A[i, j - 1]) && abs(A[i, j]) < ϵ*abs(A[i + 1, j]) && abs(A[i, j]) < ϵ*abs(A[i - 1, j])
                A[i, j] = 0
            end
        end
    end
    return A
end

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
            return HierarchicalMatrices.LowRankMatrix(zeros(T, k, 1), Diagonal(zeros(T, 1)), zeros(T, k, 1))
        end
    elseif i == 2 && j == 1 
        if hi 
            return HierarchicalMatrices.LowRankMatrix(zeros(T, k, 1), Diagonal(zeros(T, 1)), zeros(T, k, 1))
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

function densify(A::QuasiseparableTriangular{T, GT, HT}) where {T, GT, HT}
    return triu(A.G*A.H')
end

function Upper_Quasiseparable_DTT(T::Type, m::Int)
    G = zeros(T, m, 2)

    for i in 1:(m - 1)
        G[i, ((i - 1) % 2) + 1] = 2*one(T)
    end

    G[1, 1] = one(T)
    G[m, (m % 2) + 1] = zero(T)

    
    H = zeros(T, m, 2)

    for i in 1:m
        H[i, (i % 2) + 1] = one(T)*(i - 1)
    end

    return QuasiseparableTriangular{T, Matrix{T}, Matrix{T}}(G, H, 2, m, true)
end

function compute_dtt_powers(DTT::QuasiseparableTriangular{T, GT, HT}, s::Int, m::Int) where {T, GT, HT}
    DTTs = Vector{QuasiseparableTriangular{T, GT, HT}}(undef, s + 1)
    DTTs[1] = DTT

    for i in 1:s
        DTTs[i + 1] = dtt_powers_mult(DTTs[i], DTT, m)
    end
    
    return DTTs
end
#multiplies a (0, r_1)-quasiseparable matrix and a (0, r_2)-quasiseparable matrix
#check Theorem 2.4.3 and the following work from the thesis
function dtt_powers_mult(A::QuasiseparableTriangular{T, GT, HT}, B::QuasiseparableTriangular{T, GT, HT}, m::Int) where {T, GT, HT}
    Ga = A.G
    Ha = A.H
    Gb = B.G
    Hb = B.H
    #form the new generators
    U2 = zeros(T, m, A.r + B.r)
    V2 = zeros(T, m, A.r + B.r)

    U2[1:m, 1:(A.r)] = Ga
    V2[2:m, (A.r + 1):(A.r + B.r)] = Hb[2:m, :]
    #get the nontrivial blocks of the matrices delta_i
    b = Vector{Matrix{T}}(undef, m - 1)
    for i in 1:(m - 1)
        b[i] = zeros(T, A.r, B.r)
    end
    #this is not quite right - it is giving a Float64 instead of a Matrix{Float64}
    b[1] = zeros(T, A.r, B.r)
    for i in 2:(m - 1) 
        b[i] = b[i - 1] + Ha[i:i, :]'*Gb[i:i, :]
    end
    
    for i in 2:(m - 1)
       U2[i:i, (A.r + 1):(A.r + B.r)] = -Ga[i:i, :]*b[i]  
       V2[(i + 1):(i + 1), 1:(A.r)] = (b[i]*(Hb[(i + 1):(i + 1), :])')'
    end

    return QuasiseparableTriangular(U2, V2, A.r + B.r, A.n, true)
end

HierarchicalMatrix(A::ChebyshevGramMatrix) = HierarchicalMatrix(Symmetric(ToeplitzPlusHankel(A)))
SobolevHierarchicalMatrix(A::ChebyshevGramMatrix, s::Int) = SobolevHierarchicalMatrix(Symmetric(ToeplitzPlusHankel(A)), s)
#this constructor should never be touched
#change one line and everything fails because the blocks default to 0x0
function HierarchicalMatrix(A::Symmetric{T, <: ToeplitzPlusHankel{T}}) where T
    n = Base.size(A, 1)
    s = n >> 1
    AP = parent(A)
    A11 = Symmetric(AP[1:s, 1:s])
    A12 = AP[1:s, s+1:n]
    A22 = Symmetric(AP[s+1:n, s+1:n])

    H = HierarchicalMatrix(T, 2, 2)
    if n > STATICBLOCKSIZE(T)
        F = psvdfact(A12; rtol = FastTransforms.normest(A)*eps())
        r = Base.size(F.U, 2)
        if 2r < s # check if UΣV' is numerically low rank
            U = F[:U]
            Σ = Diagonal(F[:S])
            V = F[:V]
            L = HierarchicalMatrices.LowRankMatrix(U, Σ, V)
            Lt = HierarchicalMatrices.LowRankMatrix(V, Σ, U)
            H[Block(1),Block(1)] = HierarchicalMatrix(A11)
            H[Block(1),Block(2)] = L
            H[Block(2),Block(1)] = Lt
            H[Block(2),Block(2)] = HierarchicalMatrix(A22)
            return H
        end
    end
    H[Block(1),Block(1)] = Matrix(A11)
    H[Block(1),Block(2)] = Matrix(A12)
    H[Block(2),Block(1)] = Matrix(A12')
    H[Block(2),Block(2)] = Matrix(A22)
    return H
end

function SobolevHierarchicalMatrix(A::Symmetric{T, <: ToeplitzPlusHankel{T}}, s::Int) where T 
    n = Base.size(A, 1)
    AP = parent(A)
    A11 = Symmetric(AP[1:s, 1:s])
    A12 = AP[1:s, s+1:n]
    A22 = Symmetric(AP[s+1:n, s+1:n])

    H = HierarchicalMatrix(T, 2, 2)

    H[Block(1),Block(1)] = Matrix(A11)
    H[Block(1),Block(2)] = Matrix(A12)
    H[Block(2),Block(1)] = Matrix(A12')
    H[Block(2),Block(2)] = HierarchicalMatrix(A22)
    return SobolevHierarchicalMatrix(H, s, n)
end

function Hierarchical_DTT(A::AbstractMatrix{T}; min_block::Int) where T
    n = Base.size(A, 1)
    k = n >> 1
    Ap = parent(A)
    A11 = triu((Ap[1:k, 1:k]))
    A12 = Ap[1:k, k+1:n]
    A21 = Ap[k+1:n, 1:k]
    A22 = triu((Ap[k+1:n, k+1:n]))

    DTTh = HierarchicalMatrix(T,2,2)

    if n > STATICBLOCKSIZE(T) # Force DTT to have same recursion level as Hw
        F = psvdfact(A12; rtol = FastTransforms.normest(A)*eps())
        r = Base.size(F.U, 2)
        if 2r < k
            U = F[:U]
            Σ = Diagonal(F[:S])
            V = F[:V]
            L = HierarchicalMatrices.LowRankMatrix(U, Σ, V)
            DTTh[Block(1), Block(1)] = Hierarchical_DTT(A11, min_block = STATICBLOCKSIZE(T))
            DTTh[Block(1), Block(2)] = L
            DTTh[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
            #DTTh[Block(2), Block(1)] = zeros(n, n) -> upper line sets lower triangular part of DTT to show zero rank
            DTTh[Block(2), Block(2)] = Hierarchical_DTT(A22, min_block = STATICBLOCKSIZE(T))
            return DTTh
        end
    end
    DTTh[Block(1), Block(1)] = Matrix(A11)
    DTTh[Block(1), Block(2)] = Matrix(A12)
    DTTh[Block(2), Block(1)] = Matrix(A21)
    DTTh[Block(2), Block(2)] = Matrix(A22)

    return DTTh
end

function getsvd(G::Matrix{T}, H::Matrix{T}) where T 
    Q1, R1 = qr(G) 
    Q2, R2 = qr(H) 
    U1, Σ1, V1 = svd!(R1*R2') 

    return HierarchicalMatrices.LowRankMatrix(Q1*U1, Diagonal(Σ1), Q2*V1)
end

dtt_blocks = Int[]
function Hierarchical_DTT(A::QuasiseparableTriangular{T, GT, HT}; min_block::Int) where {T, GT, HT}
    n = size(A, 1)
    k = n >> 1
    hi = A.hi
    
    global dtt_blocks
    push!(dtt_blocks, k)
    #display(dtt_blocks)
    Ap = parent(A)
    #let G = Q_1R_1, H = Q_2R_2 in O(s^2n) time 
    #let R_1R_2^\top = U_1Σ_1V_1^\top in O(s^3) time
    A11 = QuasiseparableTriangular(Ap.G[1:k, :], Ap.H[1:k, :], Ap.r, k, hi)
    #A12 = Ap.G[1:k, :]*(Ap.H[k+1:n, :])'
    A12 = getsvd(Ap.G[1:k, :], Ap.H[k+1:n, :])
    A21 = zeros(T, n - k, k)
    A22 = QuasiseparableTriangular(Ap.G[k+1:n, :], Ap.H[k+1:n, :], Ap.r, n - k, hi)

    #A11 = triu((Ap[1:k, 1:k]))
    
    #A22 = triu((Ap[k+1:n, k+1:n]))

    DTTh = HierarchicalMatrix(T,2,2)

    if n > STATICBLOCKSIZE(T) # Force DTT to have same recursion level as Hw
        #L = HierarchicalMatrices.LowRankMatrix(U, Σ, V)
        DTTh[Block(1), Block(1)] = Hierarchical_DTT(A11; min_block = STATICBLOCKSIZE(T))
        DTTh[Block(1), Block(2)] = A12
        DTTh[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,n - k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
        #DTTh[Block(2), Block(1)] = zeros(n, n) -> upper line sets lower triangular part of DTT to show zero rank
        DTTh[Block(2), Block(2)] = Hierarchical_DTT(A22; min_block = STATICBLOCKSIZE(T))
        return DTTh
    end

    if A11.n <= min_block
        B11 = A11.G*A11.H'
        B11 = triu(B11)
        DTTh[Block(1), Block(1)] = B11
    else
        DTTh[Block(1), Block(1)] = A11
    end
    
    DTTh[Block(1), Block(2)] = A12
    DTTh[Block(2), Block(1)] = A21

    if A22.n <= min_block
        B22 = A22.G*A22.H'
        B22 = triu(B22)
        DTTh[Block(2), Block(2)] = B22
    else
        DTTh[Block(2), Block(2)] = A22
    end


    #DTTh[Block(2), Block(2)] = A22

    return DTTh
end

function SobolevHierarchicalDTT(A::QuasiseparableTriangular{T, GT, HT}, s::Int) where {T, GT, HT}
    n = size(A, 1)
    A11 = getblock(A, 1, s, 1, s)
    A12 = getblock(A, 1, s, s + 1, n)
    A22 = QuasiseparableTriangular(A.G[s+1:n, :], A.H[s+1:n, :], A.r, n - s, A.hi)

    #display(getblock(A22, 1, n - s, 1, n - s))

    H = HierarchicalMatrix(T, 2, 2)

    H[Block(1),Block(1)] = Matrix(A11)
    H[Block(1),Block(2)] = Matrix(A12)
    H[Block(2),Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,n - s,1), Diagonal(zeros(T,1)), zeros(T, s, 1))
    H[Block(2),Block(2)] = Hierarchical_DTT(A22; min_block=STATICBLOCKSIZE(T))

    #display(H)
    return SobolevHierarchicalMatrix(H, s, n)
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
            elseif k[j, i] == 3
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
    @assert HierarchicalMatrices.blocksize(A) == (2, 2)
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

function sanitize!(A::SobolevHierarchicalMatrix{T, AT}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    B = A.A
    s = A.s
    @assert HierarchicalMatrices.blocksize(B) == (2, 2)
    n = HierarchicalMatrices.size(B, 1)

    K = B.assigned
    #display(K)

    if K[1, 1] == 1 
        sanitize!(B.HierarchicalMatrixblocks[1, 1])
    end 

    if K[1, 2] == 2 || K[1, 2] == 0
        Bblk = B.LowRankMatrixblocks[1, 2]
        if length(Bblk.Σ) == 0
            B[Block(1), Block(2)] = HierarchicalMatrices.LowRankMatrix(zeros(T,s,1), Diagonal(zeros(T,1)), zeros(T, n - s, 1)) 
        end
    end

    if K[2, 1] == 2 || K[2, 1] == 0
        Bblk = B.LowRankMatrixblocks[2, 1]
        if length(Bblk.Σ) == 0
            B[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,n - s,1), Diagonal(zeros(T,1)), zeros(T, s, 1)) 
        end
    end

    if K[2, 2] == 1 
        sanitize!(B.HierarchicalMatrixblocks[2, 2])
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

    if ka == 0 || kb == 0
        return HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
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
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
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
    
    T = promote_type(T1, T2)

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
        return Ablk*Bblk
    end
end
#it seems like this is wrong somehow
#... but how do we fix it?
#and why doesn't this kludge fix everything?
function hmul(A::HierarchicalMatrix{T}, L::HierarchicalMatrices.LowRankMatrix{T}) where T
    #L = UΣV^T
    #AU = QR
    QRU = qr!(hmul(A, L.U))
    #RΣ = U_1Σ_1V_1^T
    #AUΣ = QU_1Σ_1V_1^T
    #AL = QU_1Σ_1V_1^⊤V^T
    SVD = svd!(QRU.R*L.Σ)
    r = HierarchicalMatrices.getrank(SVD.S)

    if r == 0 
        m = HierarchicalMatrices.size(A, 1)
        n = Base.size(L, 2)
        return HierarchicalMatrices.LowRankMatrix(zeros(T, m, 1), Diagonal(zeros(T, 1)), zeros(T, n, 1))
    end

    return HierarchicalMatrices.LowRankMatrix((QRU.Q*SVD.U)[:,1:r], Diagonal(SVD.S[1:r]), (L.V*SVD.V)[:,1:r])
end

function hmul(L::HierarchicalMatrices.LowRankMatrix{T}, A::HierarchicalMatrix{T}) where T 
    M = hmul(hierarchicaladjoint(A), HierarchicalMatrices.LowRankMatrix(L.V, L.Σ, L.U))

    return HierarchicalMatrices.LowRankMatrix(M.V, M.Σ, M.U)
end
#hmul appears to work in the H-H case
#... when there aren't zero blocks
function hmul(A::HierarchicalMatrix{T1}, B::HierarchicalMatrix{T2}) where {T1, T2}
    @assert HierarchicalMatrices.blocksize(A) == HierarchicalMatrices.blocksize(B) == (2,2)
    C = HierarchicalMatrix(promote_type(T1, T2), 2, 2)
    D111 = block_mult(A,1,1,B,1,1)
    D112 = block_mult(A,1,2,B,2,1)
    D121 = block_mult(A,1,1,B,1,2)
    D122 = block_mult(A,1,2,B,2,2)
    D211 = block_mult(A,2,1,B,1,1)
    D212 = block_mult(A,2,2,B,2,1)
    D221 = block_mult(A,2,1,B,1,2)
    D222 = block_mult(A,2,2,B,2,2)
   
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

function hmul(A::HierarchicalMatrix{T}, B::Matrix{T}) where T 
    n = HierarchicalMatrices.size(A, 1)
    r = Base.size(B, 2)
    k = n >> 1

    C = zeros(T, n, r)

    D11 = rect_block_mult(A, 1, 1, B, 1)
    D12 = rect_block_mult(A, 1, 2, B, 2)
    D21 = rect_block_mult(A, 2, 1, B, 1) 
    D22 = rect_block_mult(A, 2, 2, B, 2)

    C1 = D11 + D12
    C2 = D21 + D22

    C[1:k, :] = C1 
    C[(k + 1):n, :] = C2

    return C
end

function hmul(A::Matrix{T}, B::HierarchicalMatrix{T}) where T 
    #println("HD")
    #if Base.size(B) == (n, r)
    n = HierarchicalMatrices.size(B, 1)
    r = Base.size(A, 1)
    k = n >> 1

    C = zeros(T, r, n)

    C1 = rect_block_mult(A, 1, B, 1, 1) + rect_block_mult(A, 2, B, 2, 1)
    C2 = rect_block_mult(A, 1, B, 1, 2) + rect_block_mult(A, 2, B, 2, 2)

    C[:, 1:k] = C1 
    C[:, (k + 1):n] = C2

    return C
end

function hmul(A::HierarchicalMatrices.LowRankMatrix{T}, B::Matrix{T}) where T 
    return A*B
end

function hmul(A::Matrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    return A*B
end

function hmul(A::Matrix{T}, B::Matrix{T}) where T 
    return A*B 
end

function hmul(S1::SobolevHierarchicalMatrix{T1, AT1}, S2::SobolevHierarchicalMatrix{T2, AT2}) where {T1, T2, AT1, AT2}
    #println("Sobolev-HH") 

    A = S1.A 
    B = S2.A
    s = S1.s
    n = S1.n

    @assert HierarchicalMatrices.blocksize(A) == HierarchicalMatrices.blocksize(B) == (2,2)
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(promote_type(T1, T2), 2, 2)
    D111 = block_mult(S1,1,1,S2,1,1)
    D112 = block_mult(S1,1,2,S2,2,1)
    D121 = block_mult(S1,1,1,S2,1,2)
    D122 = block_mult(S1,1,2,S2,2,2)
    D211 = block_mult(S1,2,1,S2,1,1)
    D212 = block_mult(S1,2,2,S2,2,1)
    D221 = block_mult(S1,2,1,S2,1,2)
    D222 = block_mult(S1,2,2,S2,2,2)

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

function hadd(A::Matrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    if Base.size(B.U) == 0 || (Base.size(B.U) == 1 && abs(B.Σ[1, 1]) == 0)
        return A 
    else 
        return A + B 
    end
end 

function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    if Base.size(B.U) == 0 || (Base.size(B.U) == 1 && abs(B.Σ[1, 1]) == 0)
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

function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrix{T}) where T 
    C = HierarchicalMatrix(T, 2, 2)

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

function hadd(A::SobolevHierarchicalMatrix{T, AT}, B::HierarchicalMatrices.LowRankMatrix{T}) where {T, AT <: AbstractHierarchicalMatrix{T}}
    @assert HierarchicalMatrices.size(A.A) == Base.size(B) 

    C = hadd(A.A, B) 

    return SobolevHierarchicalMatrix(C, A.s, A.n)
end

function hadd(A::HierarchicalMatrix{T}, B::Matrix{T}) where T 
    return A + B 
end

function hadd(A::Matrix{T}, B::HierarchicalMatrix{T}) where T 
    return hadd(B, A)
end

function hadd(A::Matrix{T}, B::Matrix{T}) where T 
    return A + B
end

function hadd(A::HierarchicalMatrices.LowRankMatrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T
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

function qh_block_mult(A::QuasiseparableTriangular{T, GT, HT}, ia::Int, ja::Int, B::HierarchicalMatrix{T}, ib::Int, jb::Int) where {T, GT, HT}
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

#function hq_block_mult()

function qhmul(A::QuasiseparableTriangular{T, GT, HT}, B::HierarchicalMatrix{T}) where {T, GT, HT} 
    @assert HierarchicalMatrices.blocksize(B) == (2,2)
    @assert size(A) == HierarchicalMatrices.size(B)
    C = HierarchicalMatrix(T, 2, 2)

    D111 = qh_block_mult(A,1,1,B,1,1)
    D112 = qh_block_mult(A,1,2,B,2,1)
    D121 = qh_block_mult(A,1,1,B,1,2)
    D122 = qh_block_mult(A,1,2,B,2,2)
    D211 = qh_block_mult(A,2,1,B,1,1)
    D212 = qh_block_mult(A,2,2,B,2,1)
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

function build_DTT(T::Type, n::Integer)
    A = zeros(T, n, n)
    A[1, 2] = 1
    for j in 2:2:n #first row
        A[1, j] = j - 1
    end
    for i in 2:n #remaining rows
        for j in (i+1):n
            if isodd(j - i)
                A[i, j] = 2*(j - 1)
            end
        end
    end
    return A
end

function plothmat(H::HierarchicalMatrix)
    p1, q1 = (0, 0)
    M, N = HierarchicalMatrices.size(H)
    plt = Plots.plot(; legend = false, grid = false, aspect_ratio = :equal, yflip = true, seriestype = :shape, linecolor = :black, ylims = (1, M), yticks = [M÷4, 2*(M÷4), 3*(M÷4), M], xlims = (1, N), xticks = [N÷4, 2*(N÷4), 3*(N÷4), N], framestyle=:box, xmirror=true, size = (425, 400))
    ftsz = 12
    plothmat!(plt, H, p1, q1, ftsz)
    plt
end

function plothmat(A::ST) where ST <: SobolevHierarchicalMatrix
    H = A.A 
    s = A.s 

    M, N = HierarchicalMatrices.size(H)

    p1, q1 = (0, 0)
    M, N = HierarchicalMatrices.size(H)
    plt = Plots.plot(; legend = false, grid = false, aspect_ratio = :equal, yflip = true, seriestype = :shape, linecolor = :black, ylims = (1, M), yticks = [s, (M - s)÷4 + s, 2*((M - s)÷4) + s, 3*((M - s)÷4) + s, M], xlims = (1, N), xticks = [s, (N - s)÷4 + s, 2*((N - s)÷4) + s, 3*((N - s)÷4) + s, N], framestyle=:box, xmirror=true, size = (425, 400))
    ftsz = 12
    plothmat!(plt, H, p1, q1, ftsz)
    plt
end

function plothmat!(plt, H::HierarchicalMatrix, p1, q1, ftsz)
    M, N = HierarchicalMatrices.blocksize(H)
    p = p1
    for m = 1:M
        q = q1
        for n = 1:N
            Hmn = H.assigned[m,n]
            pt1 = (p, q)
            pt2 = pt1 .+ HierarchicalMatrices.blocksize(H, m, n)
            y1, y2 = pt1[1], pt2[1]
            x1, x2 = pt1[2], pt2[2]
            if Hmn == 1
                plothmat!(plt, H.HierarchicalMatrixblocks[m, n], p, q, max(ftsz-2, 1))
            elseif Hmn == 2
                mat = H.LowRankMatrixblocks[m, n]
                r = rank(mat)
                mm, nn = HierarchicalMatrices.size(mat)
                alpha = (mm + nn) * r / (mm * nn)
                Plots.plot!(plt, [x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1]; seriestype = :shape, linecolor = :black, fillcolor = :green, fillalpha = alpha, annotation = ((x1+x2)/2,(y1+y2)/2, Plots.text(r, ftsz)))
            elseif Hmn == 3
                Plots.plot!(plt, [x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1]; seriestype = :shape, linecolor = :black, fillcolor = :red, fillalpha = 0.3)
            end
            q += HierarchicalMatrices.blocksize(H, 1, n, 2)
        end
        p += HierarchicalMatrices.blocksize(H, m, N, 1)
    end
end

function deepcopy(W::HierarchicalMatrix{T}) where T 
    @assert HierarchicalMatrices.blocksize(W) == (2, 2)

    kw = W.assigned 

    @assert kw[1, 1] != 2 
    @assert kw[1, 2] != 1 
    @assert kw[2, 1] != 1
    @assert kw[2, 2] != 2

    W1 = HierarchicalMatrix(T, 2, 2)

    if kw[1, 1] == 1
        W1[Block(1), Block(1)] = deepcopy(W.HierarchicalMatrixblocks[1, 1])
    elseif kw[1, 1] == 3 
        W1[Block(1), Block(1)] = Base.deepcopy(W.Matrixblocks[1, 1])
    end 

    if kw[1, 2] == 2
        W12 = W.LowRankMatrixblocks[1, 2]
        W1[Block(1), Block(2)] = HierarchicalMatrices.LowRankMatrix(W12.U, W12.Σ, W12.V)
    elseif kw[1, 2] == 3 
        W1[Block(1), Block(2)] = Base.deepcopy(W.Matrixblocks[1, 2])
    end

    if kw[2, 1] == 2
        W21 = W.LowRankMatrixblocks[2, 1]
        W1[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(W21.U, W21.Σ, W21.V)
    elseif kw[2, 1] == 3 
        W1[Block(2), Block(1)] = Base.deepcopy(W.Matrixblocks[2, 1])
    end

    if kw[2, 2] == 1 
        W1[Block(2), Block(2)] = deepcopy(W.HierarchicalMatrixblocks[2, 2])
    elseif kw[2, 2] == 3 
        W1[Block(2), Block(2)] = Base.deepcopy(W.Matrixblocks[2, 2])
    end

    return W1
end 

function construct_mass_matrix(W::HierarchicalMatrix{T}, hDTTt::HierarchicalMatrix{T}, hDTTu::HierarchicalMatrix{T}) where T 
    M1 = hmul(hierarchicaladjoint(hDTTt), W)
    
    M = hmul(M1, hDTTu)
    return M
end

function construct_mass_matrix(W::SobolevHierarchicalMatrix{T}, hDTTt::SobolevHierarchicalMatrix{T}, hDTTu::SobolevHierarchicalMatrix{T}) where T 
    M1 = hmul(hierarchicaladjoint(hDTTt), W)

    M = hmul(M1, hDTTu)

    return M
end

function q_construct_mass_matrix(W::HierarchicalMatrix{T}, DTTt::QuasiseparableTriangular{T, GT, HT}, DTTu::QuasiseparableTriangular{T}) where {T, GT, HT}
    M1 = qhmul(quasiseparableadjoint(DTTt), W) 
    return qhmul(M1, DTTu)
end

function q_construct_mass_matrix(W::SobolevHierarchicalMatrix{T}, DTTt::QuasiseparableTriangular{T, GT, HT}, DTTu::QuasiseparableTriangular{T}) where {T, GT, HT}
    return qhmul(qhmul(quasiseparableadjoint(DTTt), W), DTTu)
end

function sobolevhierarchicalcholesky(W::SobolevHierarchicalMatrix{T}) where T 
    A = deepcopy(W.A)
    K = A.assigned 
    s = W.s 
    n = W.n

    @assert K[1, 1] == 3 
    @assert K[1, 2] == 3
    @assert K[2, 1] == 3 
    @assert K[2, 2] == 1

    v1 = zeros(T, n)
    v2 = zeros(T, 2n - 1) 

    v1[1] = one(T)

    A11 = A.Matrixblocks[1, 1]
    A12 = A.Matrixblocks[1, 2]
    A21 = A.Matrixblocks[2, 1]
    A22 = A.HierarchicalMatrixblocks[2, 2]

    L11 = zeros(T, s, s)
    L12 = zeros(T, s, n - s)
    L21 = zeros(T, n - s, s) 
    #L22 = zeros(T, n - s, n - s)
    temp11 = zeros(T, s, s)
    temp12 = zeros(T, s, n - s)
    temp21 = zeros(T, n - s, s)

    for i in 1:s
        #display(A11)
        #println(i)
        #display(U)
        L11[i, i] = sqrt(A11[i, i])
        L11[i+1:s, i] = A11[i+1:s, i]/L11[i, i]
        L21[:, i] = A21[:, i]/L11[i, i]
        #update the rest of A 

        #(1, 1) block 
        A11[(i+1):s, (i+1):s] = view(A11, i+1:s, i+1:s) - mul!(view(temp11, i+1:s, i+1:s), L11[i+1:s, i], L11[i+1:s, i]')
        #(1, 2) block 
        A12[i+1:s, :] = view(A12, i+1:s, :) - mul!(view(temp12, i+1:s, :), L11[i + 1:s, i:i], L21[:, i]')
        #(2, 1) block 
        A21[:, i+1:s] = view(A21, :, i+1:s) - mul!(view(temp21, :, i+1:s), L21[:, i], L11[i+1:s, i]')
        #(2, 2) block 
    end
    U, Σ, V = svd(L21)
    A22 = A22 - HierarchicalMatrices.LowRankMatrix(U, Diagonal(Σ)*Diagonal(Σ), U)
    R = HierarchicalMatrices.hierarchicalcholesky(A22)
    R1 = HierarchicalMatrix(T, 2, 2) 

    R1[Block(1), Block(1)] = Matrix(L11')
    R1[Block(1), Block(2)] = Matrix(L21') 
    R1[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T, n - s, 0), Diagonal(zeros(T, 0)), zeros(T, s, 0))
    R1[Block(2), Block(2)] = R 

    Rs = SobolevHierarchicalMatrix(R1, s, n)

    return Rs
end

function chebyshevmoments1(::Type{TT}, N::Int, w::Fun, a, b) where TT
    d = ChebyshevInterval{TT}()#-one(TT)..one(TT)
    T = ApproxFun.Chebyshev(d)
    U = ApproxFun.Ultraspherical(1, d)
    TAU = Multiplication(Fun(x->-x, T, 2), T)
    C = Conversion(T, NormalizedChebyshev(d))
    MT = C'C # Chebyshev mass matrix
    DTU = ApproxFun.Derivative(T) # Differentiation matrix
    LUT = ApproxFun.SpaceOperator(Conversion(ApproxFun.JacobiWeight(0.5, 0.5, U), ApproxFun.JacobiWeight(-0.5, -0.5, T)), U, T) # Lowering matrix
    A = Multiplication(a, T)
    B = Multiplication(b, T)
    REC = MT*(A*(LUT*DTU+TAU)+B)*inv(MT)
    @assert bandwidth(REC, 1) == bandwidth(REC, 2)
    b = bandwidth(REC, 1)
    μ = zeros(TT, N)
    for k in 0:b-1
        Tk = ApproxFun.chebyshevt(TT, k)
        μ[k+1] = sum(Fun(x->Tk(x)*w(x), space(w)))
    end
    rhs = -REC[1:N-b, 1:b]*μ[1:b]
    μ[b+1:N] .= LowerTriangular(REC[1:N-b,b+1:N])\rhs
    return μ
end
#this is not quite correct
# function jacobimoments1(::Type{TT}, S::ST, N::Int, w::Fun, a, b) where {TT, ST <: Space} 
#     @assert isa(S, Jacobi)
#     d = ChebyshevInterval{TT}() 
#     T = S 
#     β = S.b 
#     α = S.a 

#     display(a) 
#     display(b)

#     U = ApproxFun.Jacobi(β + 1, α + 1, d) 
#     TAU = Multiplication(Fun(x->(β-α-((α+β+2)*x)), T, 2), T) 
#     C = Conversion(T, NormalizedJacobi(β, α, d))
#     MT = C'C 
#     DTU = ApproxFun.Derivative(T) 
#     LUT = ApproxFun.SpaceOperator(Conversion(ApproxFun.JacobiWeight(β + 1, α + 1, U), ApproxFun.JacobiWeight(β, α, T)), U, T)
#     A = Multiplication(a, T)
#     B = Multiplication(b, T) 
#     REC = MT*(A*(LUT*DTU+TAU)+B)*inv(MT)
#     @assert bandwidth(REC, 1) == bandwidth(REC, 2)
#     b = bandwidth(REC, 1)
#     μ = zeros(TT, N)
#     p = j->Fun(T, [zeros(j); 1.0])
#     for k in 0:b-1
#         Pk = p(k)
#         μ[k+1] = sum(Fun(x->Pk(x)*w(x), space(w)))
#     end
#     rhs = -REC[1:N-b, 1:b]*μ[1:b]
#     μ[b+1:N] .= LowerTriangular(REC[1:N-b,b+1:N])\rhs
#     return μ
# end
#neither is this
# function legendremoments1(::Type{TT}, N::Int, w::Fun, a, b) where TT 
#     d = ChebyshevInterval{TT}()#-one(TT)..one(TT)
#     T = ApproxFun.Legendre(d)
#     U = ApproxFun.Jacobi(1, 1, d)
#     TAU = Multiplication(Fun(x->-2*x, T, 2), T)
#     C = Conversion(T, NormalizedLegendre(d))
#     MT = C'C # Legendre mass matrix
#     DTU = ApproxFun.Derivative(T) # Differentiation matrix
#     LUT = ApproxFun.SpaceOperator(Conversion(ApproxFun.JacobiWeight(1, 1, U), ApproxFun.JacobiWeight(0, 0, T)), U, T) # Lowering matrix
#     A = Multiplication(a, T)
#     B = Multiplication(b, T)
#     REC = MT*(A*(LUT*DTU+TAU)+B)*inv(MT)
#     @assert bandwidth(REC, 1) == bandwidth(REC, 2)
#     b = bandwidth(REC, 1)
#     μ = zeros(TT, N)
#     for k in 0:b-1
#         Pk = ApproxFun.legendre(TT, k)
#         μ[k+1] = sum(Fun(x->Pk(x)*w(x), space(w)))
#     end
#     rhs = -REC[1:N-b, 1:b]*μ[1:b]
#     μ[b+1:N] .= LowerTriangular(REC[1:N-b,b+1:N])\rhs
#     return μ
# end

function test_hmul(A::HierarchicalMatrix{T}, B::HierarchicalMatrix{T}) where T 
    @time hmul(A, B)
end 

function test_shmul(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct 
    moments = computemoments(T, fgS, n)
    s = totalorder(fgS)
    W1 = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    W2 = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[2, 2]), s) 
    D = rand(T, n, n)
    U = rand(T, n, 20) 
    V = rand(T, n, 20)
    Σ = rand(T, 20)
    sort!(Σ)
    L = HierarchicalMatrices.LowRankMatrix(U, Diagonal(Σ), V)

    @time hmul(W1, W2) 
    @time WD = Matrix(W1.A)*Matrix(W2.A)
end

function test_hmul(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct 
    moments = computemoments(T, fgS, n)
    W1 = HierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]))
    W2 = HierarchicalMatrix(ChebyshevGramMatrix(moments[2, 2])) 

    D = rand(T, n, n)
    U = rand(T, n, 20) 
    V = rand(T, n, 20)
    Σ = rand(T, 20)
    sort!(Σ)
    L = HierarchicalMatrices.LowRankMatrix(U, Diagonal(Σ), V)

    @time HW = hmul(W1, W2)

    display(meanrank(HW))

    plothmat(HW)
end 

#construct and apply a crude two-sided preconditioner
#this turns out not to improve the conditioning of the problem at all
function precondition(W::SobolevHierarchicalMatrix{T, AT}) where {T, AT<:AbstractHierarchicalMatrix{T}}
    s = W.s
    n = W.n 
    #construct - want the preconditioner approximately equal to the part of DTT^t closest to the main diagonal
    v = zeros(T, n) 
    v[1] = 1
    for i in 2:n 
        v[i] = 2*i
    end

    for i in 1:div(s, 2) 
        v[i] = v[i]^(i - 1)
    end
    
    for i in div(s, 2)+1:n 
        v[i] = v[i]^(div(s, 2))
    end 

    for i in 1:n 
        v[i] = 2^(floor(log2(v[i])))
    end 

    P = Diagonal(v)

    display(P)

    W1 = hmul(inv(P), hmul(W, inv(P))) 

    return P, W1
end

#WD = [sum(chebyshevt(j)*w0*chebyshevt(k)) + sum(chebyshevt(j)'*w1*chebyshevt(k)') + sum(chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1]
#nondiagonal inner product prototype - need to fix this to use SobolevHierarchicalMatrix
function hsobolevchebyshev(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct
    μ = fgS.μ 
    S = fgS.S 
    s = totalorder(fgS) 

    moments = computemoments(T, fgS, n)

    return hsobolevchebyshev(moments, n)
end

function hsobolevchebyshev(moments::mT, n::Int) where {T, mT<:AbstractMatrix{Vector{T}}}
    s = totalorder(moments) 
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT


    
    W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    #in the diagonal case, you only need to store two DTTs 
    #this may save some memory, but Sobolev orders large enough to show a significant benefit are uncommon
    if isa(moments, Diagonal) 
        #W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
        for i in 1:div(s, 2)
            hDTTp = SobolevHierarchicalDTT(DTTp, s)
            WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[i + 1, i + 1]), s)
            WW = construct_mass_matrix(WP, hDTTp, hDTTp)
            W = hadd(W, WW)
            DTTp = dtt_powers_mult(DTTp, DTT, n)
        end
    else 
        DTTs = compute_dtt_powers(DTT, s, n)

        hDTTs = Vector{SobolevHierarchicalMatrix{T, HierarchicalMatrix{T}}}(undef, s)

        for i in 1:s 
            hDTTs[i] = SobolevHierarchicalDTT(DTTs[i], s)
        end

        for i in 1:s 
            for t in 0:i 
                u = i - t
                if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                    WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[t + 1, u + 1]), s)
                    WW = construct_mass_matrix(WP, hDTTs[t], hDTTs[u])
                    W = hadd(W, WW)
                end
            end
        end
    end


    R = sobolevhierarchicalcholesky(W)

    return W, R
end

function hsobolevchebyshev(moments::SobolevMoments) 
    μ = moments.μ

    @assert Base.size(μ, 1) == Base.size(μ, 2)

    n = div(length(μ[1, 1]) + 1, 2)
    
    return hsobolevchebyshev(moments.μ, n)
end

function hsobolevchebyshev(μ::Matrix{Vector{T}}, s::Int, n::Int) where T
    #println("START OF PROGRAM")

    #display(μ)

    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT
    #DTTs = compute_dtt_powers(B, s, n)
    hDTTp = Hierarchical_DTT(DTT; min_block = STATICBLOCKSIZE(T))
    


    # DTTd = build_DTT(T, n)
    # #(B.G2)*(B.H2)' - C
    # dDTTs = Vector{Matrix{T}}(undef, s + 1)
    # dDTTs[1] = UniformScaling(one(T))[1:n, 1:n]
    # for i in 1:s
    #     dDTTs[i + 1] = dDTTs[i]*DTTd
    # end

    #hDTTp = Hierarchical_DTT(DTTp; min_block = STATICBLOCKSIZE(T))

    #hDTTs = Vector{HierarchicalMatrix{T}}(undef, s + 1)
    #hDTTTs = Vector{HierarchicalMatrix{T}}(undef, s + 1)
    #Ms = Vector{HierarchicalMatrix{T}}(undef, s + 1)
    #Ms[1] = HW[1]
    # display("First check:")
    # display(hadd(Ms[1], hierarchicaladjoint(Ms[1])) - 2*Ms[1])
    # display(Ms[1])
    # display(Ms[1] - hierarchicaladjoint(Ms[1]))
    W = HierarchicalMatrix(ChebyshevGramMatrix(μ[1, 1]))
    #display(W)
    for i in 1:s
        WP = HierarchicalMatrix(ChebyshevGramMatrix(μ[i + 1, i + 1]))
        W = hadd(W, correct_leading_rows_cols!(construct_mass_matrix(WP, hDTTp, hDTTp), i, i))
        #W = hadd(W, construct_mass_matrix(WP, hDTTp, hDTTp))
        DTTp = dtt_powers_mult(DTTp, DTT, n)
        hDTTp = Hierarchical_DTT(DTTp; min_block = STATICBLOCKSIZE(T))
        #display(hDTTp)
        #println(i)
        #display(W)
        
        #hDTTs[i] = Hierarchical_DTT(DTTs[i]; min_block = STATICBLOCKSIZE(T))
       
        #Ms[i + 1] = construct_mass_matrix(HW[i + 1], hDTTs[i], hDTTs[i])
       
    end

    #display(W)

    # Ws = Vector{HierarchicalMatrix{T}}(undef, s + 1)

    # Ws[1] = Ms[1]
    # display(typeof(Ms[1]))

    # for i in 2:(s + 1)
    #     display(typeof(Ws[i - 1]))
    #     display(typeof(Ms[i]))
    #     Ws[i] = hadd(Ws[i - 1], Ms[i])

    #     println("Addition of W finished")
    # end

    # Hplt = plothmat(Ws[s + 1])
    # display(Ws[s + 1])
    # plothmat(HW[3])

    # plothmat(Ws[s + 1])
    R = HierarchicalMatrices.hierarchicalcholesky(W)
    #println("W")
    #display(W)
    #display(R)

    return W, R
end

function qsobolevchebyshev(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct
    μ = fgS.μ 
    S = fgS.S 
    s = totalorder(fgS) 
         
    moments = computemoments(T, fgS, n)

    return qsobolevchebyshev(moments, n)
end

function qsobolevchebyshev(moments::mT, n::Int) where {T, mT<:AbstractMatrix{Vector{T}}}
    s = totalorder(moments) 

    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT

    
    W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    #in the diagonal case, you only need to store two DTTs 
    #this may save some memory, but Sobolev orders large enough to show a significant benefit are uncommon
    if isa(moments, Diagonal) 
        for i in 1:div(s, 2)
            WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[i + 1, i + 1]), s)
            WW = q_construct_mass_matrix(WP, DTTp, DTTp)
            W = hadd(W, WW)
            DTTp = dtt_powers_mult(DTTp, DTT, n)
        end
    else 
        DTTs = compute_dtt_powers(DTT, s, n)

        for i in 1:s 
            for t in 0:i 
                u = i - t
                if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                    #println(t)
                    #println(u) 
                    WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[t + 1, u + 1]), s)
                    WW = q_construct_mass_matrix(WP, DTTs[t], DTTs[u])
                    W = hadd(W, WW)
                end
            end
        end
    end

    R = sobolevhierarchicalcholesky(W)

    return W, R
end

function tests(T::Type, s::Int, n::Int)
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT
    r = 12
    U = randn(T, n, r)
    V = randn(T, n, r)
    L = HierarchicalMatrices.LowRankMatrix(U, Diagonal(ones(T, r)), V)
    Ld = U*V'
end

function plotsobolevchebyshev(nn::Vector{T}, ht::Vector{T}, qt::Vector{T}, hmem::Vector{T}, qmem::Vector{T}, herr::Vector{T}, qerr::Vector{T}) where T 

end

function densew(n::Int)
    S = Chebyshev()

    w0 = Fun(x->(3 + x^2 + x^4 + x^6 + 3x^8), S)
    w1 = Fun(x->((1 + 2x^6)*(1 + x^2)), S)
    w2 = Fun(x->1+2x^2+x^4+2x^6, S)

    W0 = threshold!([sum(chebyshevt(j)*w0*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
    W1 = threshold!([sum(chebyshevt(j)'*w1*chebyshevt(k)') for j in 0:n-1, k in 0:n-1], 100eps())
    W2 = threshold!([sum(chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1], 100eps())

    #display(W0)
    #display(W1)
    #display(W2)

    WD = W0 + W1 + W2

    return W0, W1, W2, WD
end

function densew(moments::SobolevMoments, s::Int, n::Int)
    W = ChebyshevGramMatrix(moments.μ[1, 1])
    DTT = build_DTT(T, n)
    DTTs = Vector{Matrix{T}}(undef, div(s, 2))
    DTTs[1] = DTT
    for i in 2:div(s, 2)
        DTTs[i] = DTTs[i - 1]*DTT
    end
    for i in 1:s 
        for t in 0:i 
            u = i - t
            if Base.isassigned(moments.μ, t + 1, u + 1) && Base.isstored(moments.μ, t + 1, u + 1) 
                println(t)
                println(u)
                WP = ChebyshevGramMatrix(moments.μ[t + 1, u + 1])
                W = W + (DTTs[t])'*WP*DTTs[u]
            end
        end 
    end

    return W
end

function densew(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct
    S = fgS.S 
    μ = fgS.μ 

    W = zeros(T, n, n)

    display(μ[1, 1].μ)
    display(chebyshevt(20)*μ[1, 1].μ*chebyshevt(20))
    display(μ[2, 2].μ)

    W00 = threshold!([sum(chebyshevt(j)*μ[1, 1].μ*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
    #W01 = threshold!([sum(chebyshevt(j)*μ[1, 2]*chebyshevt(k)') for j in 0:n-1, k in 0:n-1], 100eps())
    #W02 = threshold!([sum(chebyshevt(j)*μ[1, 3]*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1], 100eps())
    #W10 = threshold!([sum(chebyshevt(j)'*μ[2, 1]*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
    W11 = threshold!([sum(chebyshevt(j)'*μ[2, 2].μ*chebyshevt(k)') for j in 0:n-1, k in 0:n-1], 100eps())
    #W12 = threshold!([sum(chebyshevt(j)'*μ[2, 3]*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1], 100eps())
    #W20 = threshold!([sum(chebyshevt(j)''*μ[3, 1]*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
    #W21 = threshold!([sum(chebyshevt(j)''*μ[3, 2]*chebyshevt(k)') for j in 0:n-1, k in 0:n-1], 100eps())
    W22 = threshold!([sum(chebyshevt(j)''*μ[3, 3].μ*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1], 100eps()) 

    W = W00 + W11 + W22

    #display(W)
    #display(W - W')

    R = cholesky(Symmetric(W)).U 

    return W, R
end

function fastdensew(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct 
    moments = computemoments(T, fgS, n)
    s = totalorder(moments)

    if isa(fgS.S, Chebyshev)
        W = ChebyshevGramMatrix(moments[1, 1])
        DTT = build_DTT(T, n)
        DTTs = Vector{Matrix{T}}(undef, div(s, 2))
        DTTs[1] = DTT
        for i in 2:div(s, 2)
            DTTs[i] = DTTs[i - 1]*DTT
        end
        for i in 1:s 
            for t in 0:i 
                u = i - t
                if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                    WP = ChebyshevGramMatrix(moments[t + 1, u + 1])
                    W = W + (DTTs[t])'*WP*DTTs[u]
                end
            end 
        end
    end

    R = cholesky(Symmetric(W)).U 

    return W, R
end

function densesubmatrices(T::Type, n::Int)
    S = Chebyshev()

    w0 = Fun(x->(3 + x^2 + x^4 + x^6 + 3x^8), S)
    w1 = Fun(x->((1 + 2x^6)*(1 + x^2)), S)
    w2 = Fun(x->1+2x^2+x^4+2x^6, S)
    
    DTT = build_DTT(T, n) 

    W0 = threshold!([sum(chebyshevt(j)*w0*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
    W1 = threshold!([sum(chebyshevt(j)*w1*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
    W2 = threshold!([sum(chebyshevt(j)*w2*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())

    #display(W0)
    #display(W1)
    #display(W2) 

    M1 = DTT'*W1 

    #display(M1[1:4, 1:4]*DTT[1:4, 5:n])
    #display(M1[1:4, 5:n]*DTT[5:n, 5:n])

    #display(DTT'*W1)
    #display(DTT'*W1*DT)
    #display((DTT^2)'*W2*(DTT^2))
    #display((DTT')[5:n, 1:4]*W1[1:4, 1:4])
    #display((DTT')[5:n, 5:n]*W1[5:n, 1:4])
end


function checkerror(U::Matrix{T}, L::Matrix{T}, HW::HierarchicalMatrix{T}, HR::HierarchicalMatrix{T}, WD::Matrix{T}) where T 
    n = Base.size(WD, 1)
    s = Base.size(L, 2)

    #display(U)

    W = zeros(T, n, n)
    W[1:s, :] = U'
    W[:, 1:s] = U 
    W[s+1:n, s+1:n] = Matrix(HW)

    R = zeros(T, n, n)
    R[1:s, :] = L'
    R[s+1:n, s+1:n] = Matrix(HR) 

    R1 = cholesky(Symmetric(WD)) 
    println("R")
    #display(R) 
    println("R1")
    #display(R1)
    #display(Matrix(R1))
    println("W")
    #display(W)
    println("WD")
    #display(WD)
    println("R abs error")
    #display(R - R1.U)
    println("W rel error (possibly wrong)")
    #display((W - WD)./WD)

    err = R - R1.U 

    for i in 1:n 
        for j in 1:n 
            err[i, j] = err[i, j]/max(abs(R1.U[i, j]), 10*eps(T))
        end 
    end 

    #display(err)

    heatmap(log10.(abs.(err)))

    err2 = W - WD 

    for i in 1:n 
        for j in 1:n 
            err2[i, j] = err2[i, j]/max(abs(WD[i, j]), 10*eps(T))
        end 
    end 

    #display(err2)

    heatmap(log10.(abs.(err2)))

    #norm(W - WD)/norm(WD)
    #norm(R - R1.U)/norm(R1.U)
end

function test_left_mul(T::Type, n::Int)
    DTT = build_DTT(T, n)
    qDTT = Upper_Quasiseparable_DTT(T, n) 
    fgS = TestSobolevMoments(T, n) 
    moments = fgS.μ
    C = ChebyshevGramMatrix(moments[2, 2])
    hDTT = SobolevHierarchicalDTT(qDTT, 2) 
    HC = SobolevHierarchicalMatrix(C, 2)

    m = n - 2 
    k = m >> 1 
    l = k + 2  

    println("True matrix blocks:")

    #display(DTT'[3:l, 3:l]*C[3:l, 3:l])
    #display(DTT'[3:l, l+1:n]*C[l+1:n, 3:l])
    #display(DTT'[3:l, 3:l]*C[3:l, l+1:n])
    #display(DTT'[3:l, l+1:n]*C[l+1:n, l+1:n])
    #display(DTT'[l+1:n, 3:l]*C[3:l, 3:l])
    #display(DTT'[l+1:n, l+1:n]*C[l+1:n, 3:l])
    #display(DTT'[l+1:n, 3:l]*C[3:l, l+1:n])
    #display(DTT'[l+1:n, l+1:n]*C[l+1:n, l+1:n])

    #D111, D121, D212, D222 are incorrect 
    #that is, it is specifically the hierarchical-dense case that is wrong

    return hmul(hierarchicaladjoint(hDTT), HC)
end


function meanrank(H::HierarchicalMatrix)
    @assert HierarchicalMatrices.blocksize(H) == (2, 2)
    M = H.assigned
    meanrank(H, Val(M[1, 1]), Val(M[1, 2]), Val(M[2, 2]))
end

function meanrank(H::HierarchicalMatrix, ::Val{1}, ::Val{2}, ::Val{1})
    m1 = meanrank(H.HierarchicalMatrixblocks[1, 1])
    m2 = meanrank(H.HierarchicalMatrixblocks[2, 2])
    
    if length(m1) > length(m2) 
        return [m1[1:length(m1)-length(m2)]; (m1[length(m1)-length(m2)+1:length(m1)] + m2) / 2; rank(H.LowRankMatrixblocks[1, 2])]
    elseif length(m1) < length(m2)
        return [m2[1:length(m2)-length(m1)]; (m1 + m2[length(m2)-length(m1)+1:length(m2)]) / 2; rank(H.LowRankMatrixblocks[1, 2])]
    else
        return [(meanrank(H.HierarchicalMatrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2; rank(H.LowRankMatrixblocks[1, 2])]
    end
end

function meanrank(H::HierarchicalMatrix, ::Val{1}, ::Val{2}, ::Val{3})
    return [(meanrank(H.HierarchicalMatrixblocks[1, 1]) + rank(H.Matrixblocks[2, 2])) / 2; rank(H.LowRankMatrixblocks[1, 2])]
end

function meanrank(H::HierarchicalMatrix, ::Val{1}, ::Val{3}, ::Val{1})
    return [(meanrank(H.HierarchicalMatrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2; rank(H.Matrixblocks[1, 2])]
end

function meanrank(H::HierarchicalMatrix, ::Val{1}, ::Val{3}, ::Val{3})
    return [(meanrank(H.HierarchicalMatrixblocks[1, 1]) + rank(H.Matrixblocks[2, 2])) / 2; rank(H.Matrixblocks[1, 2])]
end

function meanrank(H::HierarchicalMatrix, ::Val{3}, ::Val{2}, ::Val{1})
    return [(rank(H.Matrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2; rank(H.LowRankMatrixblocks[1, 2])]
end

function meanrank(H::HierarchicalMatrix, ::Val{3}, ::Val{2}, ::Val{3})
    return [(rank(H.Matrixblocks[1, 1]) + rank(H.Matrixblocks[2, 2])) / 2; rank(H.LowRankMatrixblocks[1, 2])]
end

function meanrank(H::HierarchicalMatrix, ::Val{3}, ::Val{3}, ::Val{1})
    return [(rank(H.Matrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2; rank(H.Matrixblocks[1, 2])]
end

function meanrank(H::HierarchicalMatrix, ::Val{3}, ::Val{3}, ::Val{3})
    return [(rank(H.Matrixblocks[1, 1]) + rank(H.Matrixblocks[2, 2])) / 2; rank(H.Matrixblocks[1, 2])]
end

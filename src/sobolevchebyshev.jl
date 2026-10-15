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

    # for i in 1:2:(m - 1)
    #     G1[i, 1] = 2*one(Float64)
    #     G1[i + 1, 2] = 2*one(Float64)
    # end
    
    H = zeros(T, m, 2)

    for i in 1:m
        H[i, (i % 2) + 1] = one(T)*(i - 1)
    end

    # for i in 3:2:(m - 1)
    #     H1[i, 2] = one(Float64)*(i - 1)
    #     H1[i - 1, 1] = one(Float64)*(i - 2)
    # end

    # H1[m, 1] = one(Float64)*(m - 1)

    #display(G)
    #display(H)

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
    
    #display(U2)
    #there is more work to do yet - the errors start here
    #println(Base.size(b[1]))
    #println(Base.size(Ga))
    #println(Base.size(U2[2:2, (A.r + 1):(A.r + B.r)]))
    #println(Base.size(-Ga[2:2, :]))
    #println(Base.size(b[2]))
    #these for loops must contain off-by-one errors somewhere
    for i in 2:(m - 1)
       U2[i:i, (A.r + 1):(A.r + B.r)] = -Ga[i:i, :]*b[i]  
       V2[(i + 1):(i + 1), 1:(A.r)] = (b[i]*(Hb[(i + 1):(i + 1), :])')'
    end

    #V2[2:m, (A.r + 1):(A.r + B.r)] = Hb[2:m, :]
    #display(V2)
    # b1 = Vector{Matrix{T}}(undef, m - 1)
    # for i in 1:(m - 1)
    #     b1[i] = UniformScaling(one(T))[1:(A.r + B.r), 1:(A.r + B.r)]
    #     (b1[i])[1:A.r, (A.r + 1):(A.r + B.r)] = b[i]
    # end
    
    # for i in 2:(m - 1)
    #     U2[i:i, :] = U2[i:i, :]*inv(b1[i])
    #     V2[(i + 1):(i + 1), :] = (b1[i]*(V2[(i + 1):(i + 1), :])')'
    # end
    #display(U2)
    #display(V2)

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
        #println("Recurse")
        #display(n)
        F = psvdfact(A12; rtol = FastTransforms.normest(A)*eps())
        #F = psvdfact(A12; rtol = eps())
        r = Base.size(F.U, 2)
        if 2r < s # check if UΣV' is numerically low rank
            #display(r)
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
    
    #println(n)
    global dtt_blocks
    push!(dtt_blocks, k)
    #display(dtt_blocks)
    Ap = parent(A)
    #need to change this to use the generators
    #this part concerning the A12 block is still O(n^2) - need to fix it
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
        # F = psvdfact(A12; rank=Ap.r)
        # r = Base.size(F.U, 2)
        # U = F[:U]
        # Σ = Diagonal(F[:S])
        # V = F[:V]
        #L = HierarchicalMatrices.LowRankMatrix(U, Σ, V)
        DTTh[Block(1), Block(1)] = Hierarchical_DTT(A11; min_block = STATICBLOCKSIZE(T))
        DTTh[Block(1), Block(2)] = A12
        DTTh[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,n - k,1), Diagonal(zeros(T,1)), zeros(T, k, 1))
        #DTTh[Block(2), Block(1)] = zeros(n, n) -> upper line sets lower triangular part of DTT to show zero rank
        DTTh[Block(2), Block(2)] = Hierarchical_DTT(A22; min_block = STATICBLOCKSIZE(T))
        return DTTh
    end
        #println("Level finished!")
    # DTTh[Block(1), Block(1)] = Matrix(A11)
    # DTTh[Block(1), Block(2)] = Matrix(A12)
    # DTTh[Block(2), Block(1)] = Matrix(A21)
    # DTTh[Block(2), Block(2)] = Matrix(A22)
    # println("")
    # println(typeof(A11))
    # println(typeof(A12))
    # println(typeof(A21))
    # println(typeof(A22))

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
    # should fix these lines - the "parent" object is probably not a Matrix
    A11 = getblock(A, 1, s, 1, s)
    #display(A11)
    A12 = getblock(A, 1, s, s + 1, n)
    #display(A12)
    #display(Base.size(A.G))
    #display(Base.size(A.H))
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
    #println("block_mult")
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

    #display((ia, ja, ib, jb, ka, kb)) 
    #display((HierarchicalMatrices.size(A), HierarchicalMatrices.size(B)))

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
            #println("HH")
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            #println("HL")
            return hmul(Ablk, B.LowRankMatrixblocks[ib, jb])
        elseif kb == 3
            #println("HD")
            return hmul(Ablk, B.Matrixblocks[ib, jb])
        end

    elseif ka == 2
        Ablk = A.LowRankMatrixblocks[ia, ja]
        if kb == 1
            #println("LH")
            return hmul(Ablk, B.HierarchicalMatrixblocks[ib, jb])
        elseif kb == 2
            #println("LL")
            return Ablk*B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            #println("LD")
            return Ablk*B.Matrixblocks[ib, jb]
        end

    elseif ka == 3
        Ablk = A.Matrixblocks[ia, ja]
        if kb == 1
            #println("DH")
            Bblk = B.HierarchicalMatrixblocks[ib, jb]
            return hmul(Ablk, Bblk)
        elseif kb == 2
            #println("DL")
            Bblk = B.LowRankMatrixblocks[ib, jb]
        elseif kb == 3
            #println("DD")
            if ia == 2 && ja == 1 && ib == 1 && jb == 2 
                #println("Override")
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
    #display(HierarchicalMatrices.size(A))
    #println("Using hierarchical multiplication")
    C = HierarchicalMatrix(promote_type(T1, T2), 2, 2)
    #something isn't right with block_mult - is it still using dense matrix addition?

    #display(HierarchicalMatrices.size(A))

    # display(A.assigned) 
    # display(B.assigned)
    # println(HierarchicalMatrices.size(A))
    # println("Starting block mults:")
    # println("(1, 1) block ")
    # print("size ")
    # println(HierarchicalMatrices.size(A))
    D111 = block_mult(A,1,1,B,1,1)
    D112 = block_mult(A,1,2,B,2,1)
    # println("(1, 2) block")
    # print("size ")
    # println(HierarchicalMatrices.size(A))
    D121 = block_mult(A,1,1,B,1,2)
    D122 = block_mult(A,1,2,B,2,2)
    # println("(2, 1) block")
    # print("size ")
    # println(HierarchicalMatrices.size(A))
    D211 = block_mult(A,2,1,B,1,1)
    D212 = block_mult(A,2,2,B,2,1)
    # println("(2, 2) block")
    # print("size ")
    # println(HierarchicalMatrices.size(A))
    D221 = block_mult(A,2,1,B,1,2)
    D222 = block_mult(A,2,2,B,2,2)
    # println("Block mults done!")

    #println("Block mult types:")

    # display(HierarchicalMatrices.size(A))
    # display(size(B))

    # println(typeof(D111))
    # println(typeof(D112))
    # println(typeof(D121))
    # println(typeof(D122))
    # println(typeof(D211))
    # println(typeof(D212))
    # println(typeof(D221))
    # println(typeof(D222))
    # println("")
    # println("Starting additions:")
    # #println(D111)
    #println(D112)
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
    # println("Starting block adds:")
    # println("(1, 1) block ")
    # print("Size ")
    # println(HierarchicalMatrices.size(A))
    C11 = hadd(D111, D112)
    #println("1")
    # println("(1, 2) block ")
    # print("Size ")
    # println(HierarchicalMatrices.size(A))
    C12 = hadd(D121, D122)
    #println("2")
    # println("(2, 1) block ")
    # print("Size ")
    # println(HierarchicalMatrices.size(A))
    C21 = hadd(D211, D212)
    #println("3")
    # println("(2, 2) block ")
    # print("Size ")
    # println(HierarchicalMatrices.size(A))
    C22 = hadd(D221, D222)

    # println("Block adds done!")

    # print("Outputting a matrix of size ")
    # println(HierarchicalMatrices.size(A))
    #println("4")

    # println("Blocks:")
    # display(D111)
    # display(D112)
    # display(D121)
    # display(D122)
    # display(D211)
    # display(D212) 
    # display(D221)
    # display(D222)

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
#         println("Default")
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

function hmul(A::HierarchicalMatrix{T}, B::Matrix{T}) where T 
     #if Base.size(B) == (n, r)
    #println("HD")
    n = HierarchicalMatrices.size(A, 1)
    r = Base.size(B, 2)
    k = n >> 1

    C = zeros(T, n, r)

    #println("rect_block_mult triggered")

    D11 = rect_block_mult(A, 1, 1, B, 1)
    D12 = rect_block_mult(A, 1, 2, B, 2)
    D21 = rect_block_mult(A, 2, 1, B, 1) 
    D22 = rect_block_mult(A, 2, 2, B, 2)
    #println("D11")
    #display(D11)
    #println("D12")
    #display(D12)
    #println("D21")
    #display(D21)
    #println("D22")
    #display(D22)

    C1 = D11 + D12
    C2 = D21 + D22

    C[1:k, :] = C1 
    C[(k + 1):n, :] = C2

    return C
end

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
#for right-multiplying by DTT, the (1, 2) block is wrong - did we ever fix this?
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

    #display(typeof(D221))
    #display(typeof(D222))

    #println("Block mult types:")

    # display(HierarchicalMatrices.size(A))
    # display(size(B))

    # println(typeof(D111))
    # println(typeof(D112))
    # println(typeof(D121))
    # println(typeof(D122))
    # println(typeof(D211))
    # println(typeof(D212))
    # println(typeof(D221))
    # println(typeof(D222))
    # println("")
    # println("Starting additions:")
    # #println(D111)
    #println(D112)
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
    #display(typeof(C22))
    #display(C22)
    #println("4")

    C[Block(1), Block(1)] = C11
    C[Block(1), Block(2)] = C12
    C[Block(2), Block(1)] = C21
    C[Block(2), Block(2)] = C22

    #println("Recurse up")

    return SobolevHierarchicalMatrix(C, s, n)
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
    if Base.size(B.U) == 0 || (Base.size(B.U) == 1 && abs(B.Σ[1, 1]) == 0)
        return A 
    else 
        return A + B 
    end
end 

function hadd(A::HierarchicalMatrix{T}, B::HierarchicalMatrices.LowRankMatrix{T}) where T 
    #println("HL")
    #println(typeof(A))
    #display(HierarchicalMatrices.size(A))
    #display(HierarchicalMatrices.size(B))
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

function hadd(A::SobolevHierarchicalMatrix{T, AT}, B::HierarchicalMatrices.LowRankMatrix{T}) where {T, AT <: AbstractHierarchicalMatrix{T}}
    @assert HierarchicalMatrices.size(A.A) == Base.size(B) 

    C = hadd(A.A, B) 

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

#function hq_block_mult()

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
    # println("(1, 1) block")
    # display(C11)
    C12 = hadd(D121, D122)
    # println("(1, 2) block")
    # display(C12)
    C21 = hadd(D211, D212)
    # println("(2, 1) block")
    # display(C21)
    C22 = hadd(D221, D222)
    # println("(2, 2) block")
    # display(C22)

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
    # WP = parent(W)
    # W11 = Symmetric(WP[1:k, 1:k])
    # W12 = WP[1:k, k+1:n]
    # W22 = Symmetric(AP[k+1:n, k+1:n])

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

    # H = HierarchicalMatrix(T, 2, 2)
    # if s > STATICBLOCKSIZE(T)
    #     F = psvdfact(A12; rtol = FastTransforms.normest(A)*eps())
    #     r = Base.size(F.U, 2)
    #     if r < s # check if UΣV' is numerically low rank
    #         U = F[:U]
    #         Σ = Diagonal(F[:S])
    #         V = F[:V]
    #         L = HierarchicalMatrices.LowRankMatrix(U, Σ, V)
    #         Lt = HierarchicalMatrices.LowRankMatrix(V, Σ, U)
    #         H[Block(1),Block(1)] = HierarchicalMatrix(A11)
    #         H[Block(1),Block(2)] = L
    #         H[Block(2),Block(1)] = Lt
    #         H[Block(2),Block(2)] = HierarchicalMatrix(A22)
    #         return H
    #     end
    # end
    # H[Block(1),Block(1)] = Matrix(A11)
    # H[Block(1),Block(2)] = Matrix(A12)
    # H[Block(2),Block(1)] = Matrix(A12')
    # H[Block(2),Block(2)] = Matrix(A22)
    return W1
end 

function construct_mass_matrix(W::HierarchicalMatrix{T}, hDTTt::HierarchicalMatrix{T}, hDTTu::HierarchicalMatrix{T}) where T 
    #println("M")
    #A = hmul(hierarchicaladjoint(hDTTt), W)
    #display(A)
    #display(M)
    M1 = hmul(hierarchicaladjoint(hDTTt), W)
    
    M = hmul(M1, hDTTu)
    #display(M)
    return M
end
#only the s x s dense principal submatrix and the first nonzero column is correct here
function construct_mass_matrix(W::SobolevHierarchicalMatrix{T}, hDTTt::SobolevHierarchicalMatrix{T}, hDTTu::SobolevHierarchicalMatrix{T}) where T 
    #println("M")
    #A = hmul(hierarchicaladjoint(hDTTt), W)
    #display(A)
    #display(M)
    #display(hierarchicaladjoint(hDTTt).A)
    #the (2, 2) block of specifically this left-multiplication is wrong
    M1 = hmul(hierarchicaladjoint(hDTTt), W)

    #println("First multiplication")
    #display(M1.A)

    M = hmul(M1, hDTTu)
    #display(M)
    return M
end

function q_construct_mass_matrix(W::HierarchicalMatrix{T}, DTTt::QuasiseparableTriangular{T, GT, HT}, DTTu::QuasiseparableTriangular{T}) where {T, GT, HT}
    #println("M")
    #only the first block row of this is right?
    #A = qhmul(quasiseparableadjoint(DTTt), W)
    #display(A)
    #display(M)
    M1 = qhmul(quasiseparableadjoint(DTTt), W) 
    #println("First multiplication done!")
    return qhmul(M1, DTTu)
end

function q_construct_mass_matrix(W::SobolevHierarchicalMatrix{T}, DTTt::QuasiseparableTriangular{T, GT, HT}, DTTu::QuasiseparableTriangular{T}) where {T, GT, HT}
    #println("M")
    #only the first block row of this is right?
    #A = qhmul(quasiseparableadjoint(DTTt), W)
    #display(A)
    #display(M)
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

    #first s Cholesky steps
    # L = SobolevHierarchicalMatrix(Symmetric(ToeplitzPlusHankel(v1, v1, v2)), s)

    # KL = L.A.assigned 

    # @assert KL[1, 1] == 3 
    # @assert KL[1, 2] == 3 
    # @assert KL[2, 1] == 3 
    # @assert KL[2, 2] == 1

    A11 = A.Matrixblocks[1, 1]
    A12 = A.Matrixblocks[1, 2]
    A21 = A.Matrixblocks[2, 1]
    A22 = A.HierarchicalMatrixblocks[2, 2]

    # L11 = L.Matrixblocks[1, 1]
    # L12 = L.Matrixblocks[1, 2] 
    # L21 = L.Matrixblocks[2, 1]
    # L22 = L.Matrixblocks[2, 2]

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
        #A222 = A22 - 
        #display(L11)
        #display(L21)

        #(1, 1) block 
        A11[(i+1):s, (i+1):s] = view(A11, i+1:s, i+1:s) - mul!(view(temp11, i+1:s, i+1:s), L11[i+1:s, i], L11[i+1:s, i]')
        #println("Temp")
        #display(temp11)
        #(1, 2) block 
        A12[i+1:s, :] = view(A12, i+1:s, :) - mul!(view(temp12, i+1:s, :), L11[i + 1:s, i:i], L21[:, i]')
        #println("Temp")
        #display(temp12)
        #(2, 1) block 
        A21[:, i+1:s] = view(A21, :, i+1:s) - mul!(view(temp21, :, i+1:s), L21[:, i], L11[i+1:s, i]')
        #println("Temp")
        #display(temp21)
        #(2, 2) block

        #hierarchicalcholeskydowndate!(W, L21[:, i], s, n)
    end
    U, Σ, V = svd(L21)
    #is this line potentially problematic?
    A22 = A22 - HierarchicalMatrices.LowRankMatrix(U, Diagonal(Σ)*Diagonal(Σ), U)
    #rank-s downdate of the (2, 2) block - still need to fix this
    #A22 = A22
    #hierarchicalcholeskydowndate!(W, L21[:, i], s, n)

    #display(eigen(Matrix(W)))

    R = HierarchicalMatrices.hierarchicalcholesky(A22)

    #display(L11)
    #display(L21)
    #display(R)

    R1 = HierarchicalMatrix(T, 2, 2) 

    R1[Block(1), Block(1)] = Matrix(L11')
    R1[Block(1), Block(2)] = Matrix(L21') 
    R1[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T, n - s, 0), Diagonal(zeros(T, 0)), zeros(T, s, 0))
    R1[Block(2), Block(2)] = R 

    #display(HierarchicalMatrices.size(R1))

    #println("Hierarchical Cholesky factor:")

    #display(R1)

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

function jacobimoments1(::Type{TT}, S::ST, N::Int, w::Fun, a, b) where {TT, ST <: Space} 
    @assert isa(S, Jacobi)
    d = ChebyshevInterval{TT}() 
    T = S 
    β = S.b 
    α = S.a 

    display(a) 
    display(b)

    U = ApproxFun.Jacobi(β + 1, α + 1, d) 
    TAU = Multiplication(Fun(x->(β-α-((α+β+2)*x)), T, 2), T) 
    C = Conversion(T, NormalizedJacobi(β, α, d))
    MT = C'C 
    DTU = ApproxFun.Derivative(T) 
    LUT = ApproxFun.SpaceOperator(Conversion(ApproxFun.JacobiWeight(β + 1, α + 1, U), ApproxFun.JacobiWeight(β, α, T)), U, T)
    A = Multiplication(a, T)
    B = Multiplication(b, T) 
    REC = MT*(A*(LUT*DTU+TAU)+B)*inv(MT)
    @assert bandwidth(REC, 1) == bandwidth(REC, 2)
    b = bandwidth(REC, 1)
    μ = zeros(TT, N)
    p = j->Fun(T, [zeros(j); 1.0])
    for k in 0:b-1
        Pk = p(k)
        μ[k+1] = sum(Fun(x->Pk(x)*w(x), space(w)))
    end
    rhs = -REC[1:N-b, 1:b]*μ[1:b]
    μ[b+1:N] .= LowerTriangular(REC[1:N-b,b+1:N])\rhs
    return μ
end

function legendremoments1(::Type{TT}, N::Int, w::Fun, a, b) where TT 
    d = ChebyshevInterval{TT}()#-one(TT)..one(TT)
    T = ApproxFun.Legendre(d)
    U = ApproxFun.Jacobi(1, 1, d)
    TAU = Multiplication(Fun(x->-2*x, T, 2), T)
    C = Conversion(T, NormalizedLegendre(d))
    MT = C'C # Legendre mass matrix
    DTU = ApproxFun.Derivative(T) # Differentiation matrix
    LUT = ApproxFun.SpaceOperator(Conversion(ApproxFun.JacobiWeight(1, 1, U), ApproxFun.JacobiWeight(0, 0, T)), U, T) # Lowering matrix
    A = Multiplication(a, T)
    B = Multiplication(b, T)
    REC = MT*(A*(LUT*DTU+TAU)+B)*inv(MT)
    @assert bandwidth(REC, 1) == bandwidth(REC, 2)
    b = bandwidth(REC, 1)
    μ = zeros(TT, N)
    for k in 0:b-1
        Pk = ApproxFun.legendre(TT, k)
        μ[k+1] = sum(Fun(x->Pk(x)*w(x), space(w)))
    end
    rhs = -REC[1:N-b, 1:b]*μ[1:b]
    μ[b+1:N] .= LowerTriangular(REC[1:N-b,b+1:N])\rhs
    return μ
end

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

    #@time hmul(W1, L) 
    #@time hmul(W1, D) 
    #@time WD = Matrix(W1)*D
    @time HW = hmul(W1, W2)

    display(meanrank(HW))

    plothmat(HW)
end 

#construct and apply a crude two-sided preconditioner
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
    #apply - we need some new matrix operations for this
end

#WD = [sum(chebyshevt(j)*w0*chebyshevt(k)) + sum(chebyshevt(j)'*w1*chebyshevt(k)') + sum(chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1]
#nondiagonal inner product prototype - need to fix this to use SobolevHierarchicalMatrix
function hsobolevchebyshev(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct
    μ = fgS.μ 
    S = fgS.S 
    s = totalorder(fgS) 

    moments = computemoments(T, fgS, n)

    return hsobolevchebyshev(moments, n)


    #println("Done computing moments")
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT

    DTTs = compute_dtt_powers(DTT, s, n)

    hDTTs = Vector{SobolevHierarchicalMatrix{T, HierarchicalMatrix{T}}}(undef, s)

    # hDTTs[1] = SobolevHierarchicalDTT(DTT, s)
    # display(hDTTs[1])

    # #display(typeof(hDTTs[1]))
    # #works up to here - tomorrow, need to fix hmul to work with SobolevHierarchicalMatrix
    # for i in 1:(s - 1)
    #     hDTTs[i + 1] = hmul(hDTTs[i], hDTTs[1])
    #     println(i)
    #     display(hDTTs[i + 1].A)
    #     #println("Done!")
    # end 
    M1 = Vector{Matrix{T}}(undef, s)
    M2 = Vector{Matrix{T}}(undef, s)

    for i in 1:s 
        hDTTs[i] = SobolevHierarchicalDTT(DTTs[i], s)
    end

    Ws = Vector{SobolevHierarchicalMatrix{T, HierarchicalMatrix{T}}}(undef, s)
    
    W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    #display(eigen(Matrix(W.A)))
    Ws[1] = W
    for i in 1:s 
        for t in 0:i 
            u = i - t
            #println("Check")
            #display(μ)
            #display(moments)
            #println(t)
            #println(u)
            if Base.isassigned(moments, t + 1, u + 1)  
                #display(moments[t + 1, u + 1])
                WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[t + 1, u + 1]), s)
                #display(WP.A)
                WW = construct_mass_matrix(WP, hDTTs[t], hDTTs[u])
                #WD = Matrix(hDTTs[t].A')*Matrix(WP.A)*Matrix(hDTTs[u].A)
                #display(WD)
                #display(Matrix(WW.A))
                #display((Matrix(WW.A) - WD)./WD)
                #M1[i] = (Matrix(WW.A) - WD)./WD 
                #M2[i] = Matrix(WW.A) - WD
                if t == u 
                    #println("Saving mass matrix")
                    #println(t)
                    Ws[t + 1] = WW 
                end
                W = hadd(W, WW)
            end
        end
    end
    #display(W.A)
    #plothmat(W.A)
    #@time R = HierarchicalMatrices.hierarchicalcholesky(W.A)
    R = sobolevhierarchicalcholesky(W)

    W2 = W.A

    #println("Done!")

    return W, R
end

function hsobolevchebyshev(moments::mT, n::Int) where {T, mT<:AbstractMatrix{Vector{T}}}
    #display(moments)
    s = totalorder(moments) 
    display(s)
    #println("Checking total order")
    #println(s)
    #println(s)

    #println("Done computing moments")
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT

    

    

    #println("Done computing DTTs")

    #Ws = Vector{SobolevHierarchicalMatrix{T, HierarchicalMatrix{T}}}(undef, s)

    #display(moments)

    #display(moments[1, 1])
    
    W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    #display(eigen(Matrix(W.A)))
    #display(eigen(Matrix(W.A)))
    #Ws[1] = W
    #off-by-one error in this loop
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

        # hDTTs[1] = SobolevHierarchicalDTT(DTT, s)
        # display(hDTTs[1])

        # #display(typeof(hDTTs[1]))
        # #works up to here - tomorrow, need to fix hmul to work with SobolevHierarchicalMatrix
        # for i in 1:(s - 1)
        #     hDTTs[i + 1] = hmul(hDTTs[i], hDTTs[1])
        #     println(i)
        #     display(hDTTs[i + 1].A)
        #     #println("Done!")
        # end 

        for i in 1:s 
            hDTTs[i] = SobolevHierarchicalDTT(DTTs[i], s)
        end

        for i in 1:s 
            for t in 0:i 
                u = i - t
                if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                    WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[t + 1, u + 1]), s)
                    WW = construct_mass_matrix(WP, hDTTs[t], hDTTs[u])
                    #WD = Matrix(hDTTs[t].A')*Matrix(WP.A)*Matrix(hDTTs[u].A)
                    W = hadd(W, WW)
                end
            end
        end
    end
    #@time R = HierarchicalMatrices.hierarchicalcholesky(W.A)

    #display(cond(Matrix(W)))
    
    #P, W1 = precondition(W)

    #display(cond(Matrix(W1)))

    #display(P)

    R = sobolevhierarchicalcholesky(W)

    #sanitize!(R)

    #display(R.A.assigned)

    #display(R.A[Block(2), Block(1)])


    #println("Done!")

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


    #println("Done computing moments")
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT

    DTTs = compute_dtt_powers(DTT, s, n)

    Ws = Vector{SobolevHierarchicalMatrix{T, HierarchicalMatrix{T}}}(undef, s)
    
    W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    #display(eigen(Matrix(W.A)))
    Ws[1] = W
    for i in 1:s 
        for t in 0:i 
            u = i - t
            #println("Check")
            #display(μ)
            #display(moments)
            #println(t)
            #println(u)
            if Base.isassigned(moments, t + 1, u + 1)  
                #display(moments[t + 1, u + 1])
                WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[t + 1, u + 1]), s)
                #display(WP.A)
                WW = q_construct_mass_matrix(WP, DTTs[t], DTTs[u])
                #display(WW.A)
                if t == u 
                    #println("Saving mass matrix")
                    #println(t)
                    Ws[t + 1] = WW 
                end
                W = hadd(W, WW)
            end
        end
    end
    #display(W.A)
    #plothmat(W.A)
    #@time R = HierarchicalMatrices.hierarchicalcholesky(W.A)
    R = sobolevhierarchicalcholesky(W)

    W2 = W.A

    #println("Done!")

    return W, R
end

function qsobolevchebyshev(moments::mT, n::Int) where {T, mT<:AbstractMatrix{Vector{T}}}
    s = totalorder(moments) 
    #println(s)

    #println("Done computing moments")
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT

    

    

    #println("Done computing DTTs")

    #Ws = Vector{SobolevHierarchicalMatrix{T, HierarchicalMatrix{T}}}(undef, s)

    #display(moments)
    
    W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
    #display(eigen(Matrix(W.A)))
    #display(eigen(Matrix(W.A)))
    #display(typeof(moments))
    #Ws[1] = W
    #off-by-one error in this loop
    #in the diagonal case, you only need to store two DTTs 
    #this may save some memory, but Sobolev orders large enough to show a significant benefit are uncommon
    if isa(moments, Diagonal) 
        #W = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[1, 1]), s)
        #println("diagonal")
        for i in 1:div(s, 2)
            WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[i + 1, i + 1]), s)
            WW = q_construct_mass_matrix(WP, DTTp, DTTp)
            W = hadd(W, WW)
            DTTp = dtt_powers_mult(DTTp, DTT, n)
        end
    else 
        DTTs = compute_dtt_powers(DTT, s, n)

        # hDTTs[1] = SobolevHierarchicalDTT(DTT, s)
        # display(hDTTs[1])

        # #display(typeof(hDTTs[1]))
        # #works up to here - tomorrow, need to fix hmul to work with SobolevHierarchicalMatrix
        # for i in 1:(s - 1)
        #     hDTTs[i + 1] = hmul(hDTTs[i], hDTTs[1])
        #     println(i)
        #     display(hDTTs[i + 1].A)
        #     #println("Done!")
        # end 

        for i in 1:s 
            for t in 0:i 
                u = i - t
                if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                    #println(t)
                    #println(u) 
                    WP = SobolevHierarchicalMatrix(ChebyshevGramMatrix(moments[t + 1, u + 1]), s)
                    WW = q_construct_mass_matrix(WP, DTTs[t], DTTs[u])
                    #WD = Matrix(hDTTs[t].A')*Matrix(WP.A)*Matrix(hDTTs[u].A)
                    W = hadd(W, WW)
                end
            end
        end
    end
    
    #display(W.A)
    #@time R = HierarchicalMatrices.hierarchicalcholesky(W.A)
    R = sobolevhierarchicalcholesky(W)

    #println("Done!")

    return W, R
end

#cut out all the hierarchical casting for this one
function qsobolevchebyshev(μ::Matrix{Vector{T}}, s::Int, n::Int) where T
    #println("START OF PROGRAM")

    #μ[1, 1] = chebyshevmoments1()

    #μ[1, 1] = threshold!([sum(chebyshevt(j)*w0) for j in 0:2n-2], 100eps())
    #μ[2, 2] = threshold!([sum(chebyshevt(j)*w1) for j in 0:2n-2], 100eps())
    #μ[3, 3] = threshold!([sum(chebyshevt(j)*w2) for j in 0:2n-2], 100eps())
    #μ[4, 4] = threshold!([sum(chebyshevt(j)*w3) for j in 0:2n-2], 100eps())
    #μ[5, 5] = threshold!([sum(chebyshevt(j)*w4) for j in 0:2n-2], 100eps())

    # for i in 0:s 
    #     for j in 0:s 
    #         CG[i + 1, j + 1] = ChebyshevGramMatrix(μ[i + 1, j + 1])
    #     end 
    # end

    # for i in 0:s 
    #     HW[i + 1] = HierarchicalMatrix(CG[i + 1, i + 1])
    # end 

    #println("Done!")

    A = Matrix{T}(undef, n, n)
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT
    #DTTs = compute_dtt_powers(DTT, s, n)
    #hDTTp = Hierarchical_DTT(DTT; min_block = STATICBLOCKSIZE(T))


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
        W = hadd(W, q_construct_mass_matrix(WP, DTTp, DTTp))
        DTTp = dtt_powers_mult(DTTp, DTT, n)

        #display(DTTp)
        #display(W)
        #hDTTp = Hierarchical_DTT(DTTp; min_block = STATICBLOCKSIZE(T))
        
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

    return W, R
end

function tests(T::Type, s::Int, n::Int)
    #qhmul(Q, L) works
    DTT = Upper_Quasiseparable_DTT(T, n)
    DTTp = DTT
    r = 12
    U = randn(T, n, r)
    V = randn(T, n, r)
    L = HierarchicalMatrices.LowRankMatrix(U, Diagonal(ones(T, r)), V)
    Ld = U*V'
    #display(qhmul(DTT, L))
    #display(qhmul(DTT, Ld))
    #display(qhmul(DTT, L) - qhmul(DTT, Ld))
    #display(densify(DTT)*Ld)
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


# @time HW, HR = hsobolevchebyshev(Float64, 2, 256)
# @time HW, HR = hsobolevchebyshev(Float64, 2, 256)
# @time HW, HR = hsobolevchebyshev(Float64, 2, 512)
# @time HW, HR = hsobolevchebyshev(Float64, 2, 1024)
# @time HW, HR = hsobolevchebyshev(Float64, 2, 2048)
# @time HW, HR = hsobolevchebyshev(Float64, 2, 4096)
# @time HW, HR = hsobolevchebyshev(Float64, 2, 8192)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 256)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 256)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 512)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 1024)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 2048)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 4096)
# @time QW, QR = qsobolevchebyshev(Float64, 2, 8192)

# nn = [256, 512, 1024, 2048, 4096]
# ht = [0.140695, 0.760192, 2.439070, 8.269980, 27.312340]
# qt = [0.106593, 0.812721, 2.590833, 8.650578, 27.418247]
# hmem = [76.688*(2^20), 207.141*(2^20), 633.433*(2^20), 2.053*(2^30), 6.940*(2^30)]
# qmem = [126.714*(2^20), 317.259*(2^20), 866.908*(2^20), 2.512*(2^30), 7.753*(2^30)]
# #Frobenius norm relative errors at n = 512
# herr = [9.141205990350065e-14]
# qerr = [5.302136857509699e-11]

#display(WW - QW)
#@time WW = main(Float64, 2, 4096)

#tests(Float64, 2, 1024)

# plt = plothmat(HW)

# Plots.savefig(plt, "hierarchicalsobolevgramrank.png")

# plt = plothmat(HR)

# Plots.savefig(plt, "hierarchicalsobolevcholeskyrank.png")

# plt = plothmat(QW)

# Plots.savefig(plt, "qhierarchicalsobolevgramrank.png")

# plt = plothmat(QR)

# Plots.savefig(plt, "qhierarchicalsobolevcholeskyrank.png")



# v = [0.139792, 0.427658, 1.427227, 3.636077]
# nn = [256, 512, 1024, 2048]

# regression = zeros(Float64, 4)

# coeff = zeros(Float64, 4)

# for i in 1:4 
#     coeff[i] = v[i]/(nn[i]*(log2(nn[i])^4))
# end

# constant = (coeff[1] + coeff[2] + coeff[3] + coeff[4])/4

# for i in 1:4
#     regression[i] = constant*(nn[i]*(log2(nn[i])^4))
# end

# plt = Plots.plot(nn, v, xaxis=:log2, yaxis=:log2, grid=:true, xticks=:true, yticks=:true, xlabel="n", ylabel="time (sec)", markershape=:xcross)
# plt = Plots.plot!(nn, regression)

# Plots.savefig(plt, "hierarchicalexecutiontime.png")

#R = HierarchicalMatrices.hierarchicalcholesky(WW)
#MR = Matrix(R)

#display(R)

#display(WW - MR'*MR)

#display(norm(WW - MR'*MR)/norm(WW))

# for i in 1:n 
#     for j in 1:n 
#         C[i, j] = C[i, j]/(max(abs(Ws[s + 1][i, j]), 1))
#     end 
# end

#heatmap(log10.(abs.(Ws[s + 1] - hierarchicaladjoint(Ws[s + 1]))))

#μ1 = FastTransforms.chebyshevlogchebyshevmoments1(Float64, 2n-1)
#W1 = ChebyshevGramMatrix(μ1)

#testing code

# n = 512


# W0 = threshold!([sum(chebyshevt(j)*w0*chebyshevt(k)) for j in 0:n-1, k in 0:n-1], 100eps())
# W1 = threshold!([sum(chebyshevt(j)'*w1*chebyshevt(k)') for j in 0:n-1, k in 0:n-1], 100eps())
# W2 = threshold!([sum(chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1], 100eps())

# Wd = W0 + W1 + W2

# display(W0)
# display(W1)
# display(W2)
# display(Wd)

# err = Matrix(WW) - Wd

# display(norm(err)/norm(Wd))
# for i in 1:n 
#     for j in 1:n 
#         err[i, j] = err[i, j]/max(abs(Wd[i, j]), 1)
#     end 
# end
# heatmap(log10.(abs.(err)))
# display(err)

# display(C)
# heatmap(log10.(abs.(C)))

# # Hplt = plothmat(Ms[1])
# # Hplt = plothmat(Ms[2])
# # Hplt = plothmat(Ws[2])


# display(Ws[s + 1])
#display(Ws[s + 1] - hierarchicaladjoint(Ws[s + 1]))

# H = heatmap(log10.(abs.(Ws[s + 1] - hierarchicaladjoint(Ws[s + 1]))))

# test_hmul(Ws[1], hDTTs[1])

# display(hadd(hDTTs[1], hDTTs[2]) - densify(DTTs[1]) - densify(DTTs[2]))
# display(hmul(hDTTs[1], hDTTs[2]) - densify(DTTs[1])*densify(DTTs[2]))

# H = heatmap(log10.(abs.(hmul(hDTTs[1], hDTTs[2]) - densify(DTTs[1])*densify(DTTs[2]))))

#println("Start of testing:")

#plothmat(hmul(hDTTs[1], hDTTs[2]))
#display(hmul(hDTTs[1], hDTTs[2]))
#println("Checkpoint")
#display(Matrix(hDTTs[1])*Matrix(hDTTs[2]))
#plothmat(hDTTs[2])

#Hplt = heatmap(log10.(abs.(hmul(hDTTs[1], hDTTs[2]) - Matrix(hDTTs[1])*Matrix(hDTTs[2]))))

#it is hmul(H, L) itself that is not working correctly

#display(block_mult(hDTTs[1], 1, 1, hDTTs[2], 1, 2))

#A1 = Matrix(hDTTs[1][1:(n >> 1), 1:(n >> 1)])
#B1 = Matrix(hDTTs[2][1:(n >> 1), ((n >> 1) + 1):n])
#display(A1*B1)

#heatmap(log10.(abs.(block_mult(hDTTs[1], 1, 1, hDTTs[2], 1, 2) - A1*B1)))
#display(hDTTs[1].HierarchicalMatrixblocks[1, 1])
#display(A1)

# display(densify(DTTs[1])[1:(n >> 1), 1:(n >> 1)]*densify(DTTs[2])[1:(n >> 1), ((n >> 1) + 1):n])

# display(hDTTs[1])
# display(densify(DTTs[1]))
# display(hDTTs[1] - densify(DTTs[1]))

#heatmap(log10.(abs.(hDTTs[1] - densify(DTTs[1]))))




# println("Loop finished!")
# println("Loop finished!")

#M = hmul(hDTTTs[1], HW[2])

#display(M)

#println("Construction finished!")

# W = ChebyshevGramMatrix(μ)
# HW = HierarchicalMatrix(W)
# R = HierarchicalMatrices.hierarchicalcholesky(HW)

# plothmat(HW)
# savefig(FTDS*"/hierarchicalgramrank.pdf")
# plothmat(R)
# savefig(FTDS*"/hierarchicalcholeskyrank.pdf")



#a = Fun(x -> (x-0.5)*(x-0.25)*(x+0.25)*(x+0.5), Chebyshev())
#b = Fun(x -> 2*x*a(x) - (1-x^2)*( -0.5*(x-0.25)*(x+0.25)*(x+0.5) - 0.25*(x-0.5)*(x+0.25)*(x+0.5) + 0.25*(x-0.5)*(x-0.25)*(x+0.5) + 0.5*(x-0.5)*(x-0.25)*(x+0.25) ), Chebyshev())
#S = JacobiWeight(0.0, 0.5, Chebyshev(-1..(-0.5)))∪JacobiWeight(0.5, 0.25, Chebyshev(-0.5..(-0.25)))∪JacobiWeight(0.25, -0.25, Chebyshev(-0.25..0.25))∪JacobiWeight(-0.25, -0.5, Chebyshev(0.25..0.5))∪JacobiWeight(-0.5, 0.0, Chebyshev(0.5..1))
#w = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, S)

# n = 8192
#μ = chebyshevmoments1(Float64, 2n-1, w, a, b)
# W = ChebyshevGramMatrix(μ)
# HW = HierarchicalMatrix(W)
# R = HierarchicalMatrices.hierarchicalcholesky(HW)

# plothmat(HW)
# Plots.savefig(FTDS*"/modifiedchebyshevgramrank.pdf")
# plothmat(R)
# Plots.savefig(FTDS*"/modifiedchebyshevcholeskyrank.pdf")


function meanrank(H::HierarchicalMatrix)
    @assert HierarchicalMatrices.blocksize(H) == (2, 2)
    M = H.assigned
    meanrank(H, Val(M[1, 1]), Val(M[1, 2]), Val(M[2, 2]))
end

function meanrank(H::HierarchicalMatrix, ::Val{1}, ::Val{2}, ::Val{1})
    #println("Start")
    #display(H.assigned)
    #display(HierarchicalMatrices.size(H))
    #display((meanrank(H.HierarchicalMatrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2)
    #display([(meanrank(H.HierarchicalMatrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2; rank(H.LowRankMatrixblocks[1, 2])])
    #display(meanrank(H.HierarchicalMatrixblocks[1, 1]))
    #display(meanrank(H.HierarchicalMatrixblocks[2, 2]))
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

# rW = meanrank(HW)[3:end]
# rR = meanrank(R)[3:end]

# nn = [size(R, 2)*2.0^i for i in -length(rW):-1]
# log2nn = log2.(nn)

# c = [ones(length(nn)) log2.(log2nn)]\log2.(rW)
# rWapprox = exp2(c[1]).*log2nn.^c[2]
# norm(rW - rWapprox)

# c = [ones(length(nn)) log2.(log2nn)]\log2.(rR)
# rRapprox = exp2(c[1]).*log2nn.^c[2]
# norm(rR - rRapprox)

# Plots.scatter(rW; label="Gram matrix", xlim=(0,length(rW)+1), ylim = (0,1.25*maximum(rW)))
# #scatter(rW; label="Gram matrix", xlim=(0,length(rW)+1), ylim = (1,10*maximum(rW)), yscale=:log10)
# Plots.scatter!(rR; label="Cholesky factor")
# Plots.plot!(rWapprox; label="Gram matrix trend")
# Plots.plot!(rRapprox; label="Cholesky factor trend")
# Plots.xlabel!("Level")
# Plots.ylabel!("Average rank")
# Plots.savefig(FTDS*"/hierarchicalaveragerank.pdf")







#=
N = 2 .^ (7:18)
N̄ = 3
N̂ = 3
Ñ = 30

t = zeros(Float64, length(N), 3)

j = 1
for n in N
    μ = FastTransforms.chebyshevlogchebyshevmoments1(Float64, 2n-1)
    W = ChebyshevGramMatrix(μ)
    HW = HierarchicalMatrix(W)
    for _ in 1:N̄
        t[j, 1] += @elapsed HierarchicalMatrix(W)
    end
    t[j, 1] /= N̄
    R = HierarchicalMatrices.hierarchicalcholesky(HW)
    for _ in 1:N̂
        t[j, 2] += @elapsed HierarchicalMatrices.hierarchicalcholesky(HW)
    end
    t[j, 2] /= N̂
    x = randn(size(R, 2))
    R*x
    R*x
    for _ in 1:Ñ
        t[j, 3] += @elapsed R*x
    end
    t[j, 3] /= Ñ
    println("Done n = $n. t_c = $(t[j, 1]), t_f = $(t[j, 2]), t_e = $(t[j, 3])")
    j += 1
end

@show t
=#

# N = 2 .^ (7:18)
# t = [0.004176836333333334 0.0003131943333333333 3.764266666666667e-6; 0.023664857666666667 0.0016623293333333335 1.1661766666666667e-5; 0.06330003066666666 0.006319998 3.2749199999999995e-5; 0.13509359666666668 0.021327742333333333 9.592826666666667e-5; 0.2942801826666666 0.07739222966666666 0.0002516369; 0.6685515103333333 0.2432555346666667 0.0006120455; 1.313771193 0.556692078 0.0015064601666666666; 2.669467378666667 2.1934256330000004 0.0041166364333333335; 5.582072653666667 5.524606075333334 0.009207750533333333; 11.851429595333334 13.584129628333335 0.020483904133333335; 23.82680287566667 35.899445723 0.04764442846666666; 54.98584648033333 94.54344645433333 0.11007598380000001]

# import PyPlot

# trend1 = nn -> nn*log2(nn)^4
# # trend2 = N -> N*log2(N-64)^3

# PyPlot.figure(1)
# PyPlot.clf()
# PyPlot.loglog(nn, v)
# PyPlot.loglog(nn, trend1.(nn).*(v[end]/trend1(nn[end])), "k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("Calculation Time (s)")
# PyPlot.legend(["Hierarchical Sobolev-Gram","\$\\mathcal{O}(n\\log^4n)\$"])
# PyPlot.grid(true)
# PyPlot.savefig("hierarchicalsobolevtime.png", bbox_inches="tight")



# x = R\b

# function solve(R::Matrix{T}, b::Vector{T}) where T
#     x = UpperTriangular(R)\b
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}) where T
#     @assert blocksize(R) == (2, 2)
#     M = R.assigned
#     return solve(R, b, Val(M[1, 1]), Val(M[1, 2]), Val(M[2, 2]))
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{2}, ::Val{1}) where T
#     n = size(R, 2)
#     s = size(R.HierarchicalMatrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
#     x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{2}, ::Val{3}) where T
#     n = size(R, 2)
#     s = size(R.HierarchicalMatrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.Matrixblocks[2, 2], b2)
#     x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{3}, ::Val{1}) where T
#     n = size(R, 2)
#     s = size(R.HierarchicalMatrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
#     x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{3}, ::Val{3}) where T
#     n = size(R, 2)
#     s = size(R.HierarchicalMatrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.Matrixblocks[2, 2], b2)
#     x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{2}, ::Val{1}) where T
#     n = size(R, 2)
#     s = size(R.Matrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
#     x1 = solve(R.Matrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{2}, ::Val{3}) where T
#     n = size(R, 2)
#     s = size(R.Matrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.Matrixblocks[2, 2], b2)
#     x1 = solve(R.Matrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{3}, ::Val{1}) where T
#     n = size(R, 2)
#     s = size(R.Matrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
#     x1 = solve(R.Matrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

# function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{3}, ::Val{3}) where T
#     n = size(R, 2)
#     s = size(R.Matrixblocks[1, 1], 2)
#     b1 = b[1:s]
#     b2 = b[s+1:n]
#     x2 = solve(R.Matrixblocks[2, 2], b2)
#     x1 = solve(R.Matrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
#     return [x1; x2]
# end

#H
#=
N = 2 .^ (7:18)
err = zeros(Float64, length(N), 2)
j = 1
for n in N
    μ = FastTransforms.chebyshevlogchebyshevmoments1(Float64, 2n-1)
    W = ChebyshevGramMatrix(μ)
    HW = HierarchicalMatrix(W)
    R = HierarchicalMatrices.hierarchicalcholesky(HW)
    x = randn(size(R, 2))
    y = R*x
    z = solve(R, y)
    err[j, 1] = norm(x-z)/norm(x)
    err[j, 2] = norm(x-z, Inf)/norm(x, Inf)
    println("Done n = $n. ϵ₂ = $(err[j, 1]), ϵ∞ = $(err[j, 2]).")
    j += 1
end

@show err
=#

# N = 2 .^ (7:18)
# err = [5.1100438982253365e-15 3.780320832949451e-15; 1.1655225410671968e-14 7.605974234380462e-15; 2.166987679135726e-14 1.2290352704594171e-14; 1.6310596668480376e-14 1.5581648762218897e-14; 2.3424440808866028e-14 1.9310005080239045e-14; 5.913161332482011e-14 2.858055090114095e-14; 9.549412257968696e-14 4.3724765785817425e-14; 2.095488692051858e-13 7.079954166712614e-14; 8.202073612852841e-14 5.2784332528296084e-14; 1.7141626944485899e-13 7.843936626706842e-14; 7.72703779886678e-13 3.169723817316884e-13; 4.8246588591092606e-12 1.642710045184603e-12]

# PyPlot.figure(2)
# PyPlot.clf()
# PyPlot.loglog(N, err[:, 1], "xk", N, err[:, 2], ".k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("Relative Error")
# PyPlot.legend(["2-norm", "∞-norm"])
# PyPlot.grid(true)
# PyPlot.savefig(FTDS*"/hierarchicalerror.pdf", bbox_inches="tight")

#println("END OF PROGRAM")

#Hplt

# close(errorWrite)

#     errors = readavailable(errorRead)

#     close(errorRead)

#     logfile = open("errors.log", "a")
#     write(logfile, errors)
#     close(logfile)

#     close(outWrite)

#     output = readavailable(outRead)

#     close(outRead)

#     outfile = open("output.log", "a")
#     write(outfile, output)
#     close(outfile)
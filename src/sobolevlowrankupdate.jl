using LinearAlgebra, HierarchicalMatrices, BandedMatrices, SemiseparableMatrices, PyPlot, Plots, InfiniteLinearAlgebra, ArrayLayouts, ApproxFun

import Base: size

struct SpdDpss{T}
    D::Diagonal{T, Vector{T}} 
    U::Matrix{T} 
    V::Matrix{T}

    function SpdDpss{T}(D::Diagonal{T, Vector{T}}, U::Matrix{T}, V::Matrix{T}) where T 
        @assert Base.size(D, 1) == Base.size(D, 2) 
        @assert Base.size(D, 1) == Base.size(U, 1)
        @assert Base.size(U, 2) < Base.size(U, 1)
        @assert Base.size(U, 1) == Base.size(V, 1) 
        @assert Base.size(U, 2) == Base.size(V, 2)

        new{T}(D, U, V)
    end
end

SpdDpss(D::Diagonal{T, Vector{T}}, U::Matrix{T}, V::Matrix{T}) where T = SpdDpss{T}(D, U, V)

struct TriangularDpss{T} 
    D::Diagonal{T, Vector{T}} 
    U::Matrix{T} 
    V::Matrix{T}
    hi::Bool

    function TriangularDpss{T}(D::Diagonal{T, Vector{T}}, U::Matrix{T}, V::Matrix{T}, hi::Bool) where T 
        @assert Base.size(D, 1) == Base.size(D, 2) 
        @assert Base.size(D, 1) == Base.size(U, 1)
        @assert Base.size(U, 2) < Base.size(U, 1)
        @assert Base.size(U, 1) == Base.size(V, 1) 
        @assert Base.size(U, 2) == Base.size(V, 2)

        new{T}(D, U, V, hi)
    end 
end 

TriangularDpss(D::Diagonal{T, Vector{T}}, U::Matrix{T}, V::Matrix{T}, hi::Bool) where T = TriangularDpss{T}(D, U, V, hi)

function Matrix(DUVT::SpdDpss{T}) where T 
    D = DUVT.D 
    U = DUVT.U 
    V = DUVT.V 

    return Matrix(D) + tril(U*V') + triu(V*U')
end

function Matrix(DUVT::TriangularDpss{T}) where T 
    D = DUVT.D 
    U = DUVT.U 
    V = DUVT.V 
    hi = DUVT.hi 

    if hi 
        return Matrix(D) + triu(V*U')
    else 
        return Matrix(D) + tril(U*V') 
    end    
end

function QuasiseparableMatrix(DUVT::SpdDpss{T}) where T 
    D = DUVT.D 
    U = DUVT.U 
    V = DUVT.V 

    for i in 1:size(D, 1) 
        D[i, i] = D[i, i] + 2*dot(U[i, :], V[i, :])
    end 

    return QuasiseparableMatrix(U, V, D, V, U, size(U, 2), size(V, 2), size(U, 1), true) 
end

function QuasiseparableMatrix(DUVT::TriangularDpss{T}) where T 
    D = DUVT.D 
    U = DUVT.U 
    V = DUVT.V  
    n = Base.size(U, 1)

    #display(U) 
    #display(V)

    #println("Check") 
    #display(D)
    D1 = zeros(T, n) 

    for i in 1:Base.size(D, 1) 
        D1[i] = D[i, i] + dot(U[i, :], V[i, :]) 
    end
    #println("Check")
    #display(D1)

    if DUVT.hi 
        return QuasiseparableMatrix(zeros(T, n, 0), zeros(T, n, 0), Diagonal(D1), V, U, 0, Base.size(U, 2), Base.size(U, 1), true)
    else 
        return QuasiseparableMatrix(U, V, Diagonal(D1), zeros(T, n, 0), zeros(T, n, 0), Base.size(U, 2), 0, Base.size(U, 1), true)
    end
end

#computes the Cholesky factorization of an SPD diagonal plus semiseparable matrix in O(r^2n) time
#confirmed through testing - this works
function lrcholesky(DUVT::SpdDpss{T}) where T 
    D = DUVT.D 
    U = DUVT.U
    V = DUVT.V   
    #we want to choose the diagonal entries such that 
    L = zeros(T, Base.size(D, 1)) 
    D1 = zeros(T, Base.size(D, 1)) 
    #U1 = zeros(T, Base.size(U, 1), Base.size(U, 2)) 
    V1 = zeros(T, Base.size(V, 1), Base.size(V, 2))

    n = Base.size(U, 1)
    r = Base.size(U, 2)
    #array of dot products of the columns of V1
    V1dots = zeros(T, r, r)
    #O(r)
    L[1] = sqrt(D[1, 1] + 2*dot(U[1, :], V[1, :]))
    #D1[1] = sgn(D[1, 1])*sqrt(abs(D[1, 1]))
    
    #now we have that dot(U[1, :], V1[1, :]) = L[1] - D1[1] 
    #we can pick an arbitrary solution to this equation
    # Usum = vecnorm(U[1, :], 1)

    # for i in 1:r 
    #     V1[1, i] = (L[1] - D1[1])*(U[1, i]/Usum)
    # end
    #O(r)
    for i in 1:r 
        V1[1, i] = V[1, i]/L[1] 
    end
    #update V1dots 
    #O(r^2)
    for i in 1:r 
        for j in 1:r 
            V1dots[i, j] = V1dots[i, j] + V1[1, i]*V1[1, j]
        end 
    end

    #we now know the first column of L - it's the sum for i in 1:r of U[:, i]V1[1, i], plus some diagonal entry
    #we can now get D1[1]
    #O(r)
    D1[1] = L[1] - dot(U[1, :], V1[1, :]) 

    for p in 2:n 
        #calculate the diagonal entry 
        #need to get L[p, 1:p - 1] = \sum_{i = 1}^{r}{u_iv_i^\top}[p, 1:p - 1] = \sum_{i = 1}^{r}U[p, i]V1[1:(p - 1), i] 
        #this step takes O(rn) time if done naively - can we do some dynamic programming here?
        #then L[p, 1:p - 1]L[p, 1:p - 1]^\top = \sum_{i = 1}^{r}U[p, i]V1[1:(p - 1), i](\sum_{i = 1}^{r}U[p, i]V1[1:(p - 1), i])^\top 
        # = \sum_{i = 1}^{r}\sum_{j = 1}^{r}U[p, i]U[p, j]dot(V1[1:(p - 1), i], V1[1:(p - 1), j]) = \sum_{i = 1}^{r}\sum_{j = 1}^{r}U[p, i]U[p, j]V1dots[i, j] 
        #O(r^2)
        offset = 0
        for i in 1:r 
            for j in 1:r 
                offset = offset + U[p, i]*U[p, j]*V1dots[i, j]
            end 
        end 
        #O(r)
        L[p] = sqrt(D[p, p] + 2*dot(U[p, :], V[p, :]) - offset) 
        #get the corresponding row of V1 
        #now we have that L[1:p, 1:p]V1[1:p, i] = V[1:p, i]
        #in particular, L[p, 1:p]V1[1:p, i] = V[p, i] 
        #we have that L[p, 1:p - 1]V1[1:p - 1, j] = \sum_{i = 1}^{r}(U[p, i]V1[1:(p - 1), i]^\top)V1[1:p - 1, j] = \sum_{i = 1}^{r}U[p, i]V1dots[i, j]
        #thus \sum_{i = 1}^{r}U[p, i]V1dots[i, j] + L[p, p]V1[p, j] = V[p, j] 
        #O(r^2)
        for j in 1:r 
            prev = 0
            for i in 1:r 
                prev = prev + U[p, i]*V1dots[i, j]
            end
            V1[p, j] = (V[p, j] - prev)/L[p]
        end 
        #update V1dots 
        #O(r^2)
        for i in 1:r 
            for j in 1:r 
                V1dots[i, j] = V1dots[i, j] + V1[p, i]*V1[p, j]
            end 
        end
        #get the corresponding entry of D1
        #O(r)
        D1[p] = L[p] - dot(U[p, :], V1[p, :]) 
    end

    return TriangularDpss(Diagonal(D1), U, V1, true)
end

#import Base: size
#inverse of a lower triangular SobolevHierarchicalMatrix

function hierarchicaladjoint(R::HierarchicalMatrix{T}) where T 
    B = HierarchicalMatrix(T, 2, 2)

    k = zeros(Int, 2, 2)
     
    for i in 1:2
        for j in 1:2
            k[i, j] = R.assigned[i, j]
            B.assigned[i, j] = k[j, i]
        end
    end
    
    #display(k)

    for i in 1:2
        for j in 1:2
            if k[j, i] == 1
                B.HierarchicalMatrixblocks[i, j] = hierarchicaladjoint(R.HierarchicalMatrixblocks[j, i])
                B[Block(i), Block(j)] = B.HierarchicalMatrixblocks[i, j]
            elseif k[j, i] == 2
                B.LowRankMatrixblocks[i, j] = hierarchicaladjoint(R.LowRankMatrixblocks[j, i])
                B[Block(i), Block(j)] = B.LowRankMatrixblocks[i, j]
            elseif k[j, i] == 3
                #println("Dense")
                B.Matrixblocks[i, j] = Base.adjoint(R.Matrixblocks[j, i])
                B[Block(i), Block(j)] = B.Matrixblocks[i, j]
            else
                #println(stderr, "ALERT!")
            end
        end
    end

    return B
end

function lthmul(A::HierarchicalMatrix{T}, B::Matrix{T}) where T 
    if HierarchicalMatrices.size(A) == Base.size(B)
        return A*B 
    else 
        #if Base.size(B) == (n, r)
        n = HierarchicalMatrices.size(A, 1)
        r = Base.size(B, 2)
        k = n >> 1

        C = zeros(T, n, r)

        C1 = rect_block_mult(A, 1, 1, B, 1)
        C2 = rect_block_mult(A, 2, 1, B, 1) + rect_block_mult(A, 2, 2, B, 2)

        C[1:k, :] = C1 
        C[(k + 1):n, :] = C2

        return C
    end
end

function exchange!(v::Vector{T}) where T 
    n = length(v)
    p = zeros(Int, n)
    
    for i in 1:n 
        p[i] = n + 1 - i 
    end

    return v[p]
end

function exchange!(L::HierarchicalMatrix{T}) where T 
    @assert blocksize(L) = (2, 2)
    L1 = HierarchicalMatrix(T, 2, 2)
    for i in 1:2
        for j in 1:2 
            L1[Block(i), Block(j)] = exchange!(L[Block(3 - i), Block(3 - j)])
        end 
    end

    return L1
end

function exchange!(M::HierarchicalMatrices.LowRankMatrix{T}) where T 
    U = M.U 
    V = M.V 

    n = size(U, 1)

    p = zeros(Int, n)
    
    for i in 1:n 
        p[i] = n + 1 - i 
    end 

    M1 = HierarchicalMatrices.LowRankMatrix(U[p, :], M.Σ, V[p, :])

    return M1
end 

function exchange!(M::Matrix{T}) where T 
    n = size(U, 1) 

    for i in 1:n 
        p[i] = n + 1 - i 
    end

    return M[p, p]
end

function sanitize!(R::SobolevHierarchicalMatrix{T}) where T 
    M = R.A 

    @assert HierarchicalMatrices.blocksize(M) == (2, 2) 
    @assert HierarchicalMatrices.size(M, 1) == HierarchicalMatrices.size(M, 2)

    n = R.n 
    s = R.s 

    M[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T, n - s, 1), Diagonal(zeros(T, 1)), zeros(T, s, 1))

    sanitize!(M.HierarchicalMatrixblocks[2, 2]) 

    return SobolevHierarchicalMatrix(M, s, n)
end

function sanitize!(R::HierarchicalMatrix{T}) where T 
    @assert HierarchicalMatrices.blocksize(R) == (2, 2)
    @assert HierarchicalMatrices.size(R, 1) == HierarchicalMatrices.size(R, 2)
    n = HierarchicalMatrices.size(R, 1)
    k = n >> 1

    K = R.assigned

    if K[1, 1] == 1 
        sanitize!(R.HierarchicalMatrixblocks[1, 1])
    end 

    if K[2, 2] == 1 
        sanitize!(R.HierarchicalMatrixblocks[2, 2])
    end

    if K[2, 1] != 3
        R[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1)) 
    end
end

#solves Rx = b where R is HODLR
function solve(R::HierarchicalMatrix{T}, b::Vector{T}) where T
    @assert blocksize(R) == (2, 2)
    M = R.assigned
    return solve(R, b, Val(M[1, 1]), Val(M[1, 2]), Val(M[2, 2]))
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{2}, ::Val{1}) where T
    n = size(R, 2)
    s = size(R.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
    x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{2}, ::Val{3}) where T
    n = size(R, 2)
    s = size(R.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.Matrixblocks[2, 2], b2)
    x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{3}, ::Val{1}) where T
    n = size(R, 2)
    s = size(R.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
    x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{3}, ::Val{3}) where T
    n = size(R, 2)
    s = size(R.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.Matrixblocks[2, 2], b2)
    x1 = solve(R.HierarchicalMatrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{2}, ::Val{1}) where T
    n = size(R, 2)
    s = size(R.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
    x1 = solve(R.Matrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{2}, ::Val{3}) where T
    n = size(R, 2)
    s = size(R.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.Matrixblocks[2, 2], b2)
    x1 = solve(R.Matrixblocks[1, 1], b1 - R.LowRankMatrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{3}, ::Val{1}) where T
    n = size(R, 2)
    s = size(R.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.HierarchicalMatrixblocks[2, 2], b2)
    x1 = solve(R.Matrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
    return [x1; x2]
end

function solve(R::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{3}, ::Val{3}) where T
    n = size(R, 2)
    s = size(R.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x2 = solve(R.Matrixblocks[2, 2], b2)
    x1 = solve(R.Matrixblocks[1, 1], b1 - R.Matrixblocks[1, 2]*x2)
    return [x1; x2]
end
function solve(L::SobolevHierarchicalMatrix{T, AT}, b::Vector{T}) where {T, AT <: AbstractHierarchicalMatrix{T}}
    n = L.n 
    s = L.s 
    A = L.A 

    b1 = b[1:s]
    b2 = b[s+1:n]

    x1 = solve(A.Matrixblocks[1, 1], b1)
    x2 = solve(A.HierarchicalMatrixblocks[2, 2], b2 - A.Matrixblocks[2, 1]*x1) 

    return [x1; x2]
end
#solve Lx = b where L is HODLR 
function solve(L::HierarchicalMatrix{T}, b::Vector{T}) where T
    @assert HierarchicalMatrices.blocksize(L) == (2, 2)
    M = L.assigned
    return solve(L, b, Val(M[1, 1]), Val(M[2, 1]), Val(M[2, 2]))
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{2}, ::Val{1}) where T
    n = size(L, 2)
    s = size(L.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.HierarchicalMatrixblocks[1, 1], b1)
    x2 = solve(L.HierarchicalMatrixblocks[2, 2], b2 - L.LowRankMatrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{2}, ::Val{1}) where T
    n = size(L, 2)
    s = size(L.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.Matrixblocks[1, 1], b1)
    x2 = solve(L.HierarchicalMatrixblocks[2, 2], b2 - L.LowRankMatrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{3}, ::Val{1}) where T
    n = size(L, 2)
    s = size(L.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.HierarchicalMatrixblocks[1, 1], b1)
    x2 = solve(L.HierarchicalMatrixblocks[2, 2], b2 - L.Matrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{3}, ::Val{1}) where T
    n = size(L, 2)
    s = size(L.HierarchicalMatrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.Matrixblocks[1, 1], b1)
    x2 = solve(L.HierarchicalMatrixblocks[2, 2], b2 - L.Matrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{2}, ::Val{3}) where T
    n = size(L, 2)
    s = size(L.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.HierarchicalMatrixblocks[1, 1], b1)
    x2 = solve(L.Matrixblocks[2, 2], b2 - L.LowRankMatrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{2}, ::Val{3}) where T
    n = size(L, 2)
    s = size(L.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.Matrixblocks[1, 1], b1)
    x2 = solve(L.Matrixblocks[2, 2], b2 - L.LowRankMatrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{1}, ::Val{3}, ::Val{3}) where T
    n = size(L, 2)
    s = size(L.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.HierarchicalMatrixblocks[1, 1], b1)
    x2 = solve(L.Matrixblocks[2, 2], b2 - L.Matrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::HierarchicalMatrix{T}, b::Vector{T}, ::Val{3}, ::Val{3}, ::Val{3}) where T
    n = size(L, 2)
    s = size(L.Matrixblocks[1, 1], 2)
    b1 = b[1:s]
    b2 = b[s+1:n]
    x1 = solve(L.Matrixblocks[1, 1], b1)
    x2 = solve(L.Matrixblocks[2, 2], b2 - L.Matrixblocks[2, 1]*x1)
    return [x1; x2]
end

function solve(L::Matrix{T}, b::Vector{T}) where T 
    @assert Base.size(L, 1) == Base.size(L, 2) 
    
    return L\b
end


#this is correct now
#but it is O(n^2) - a banded version needs to exist
#does the banded version need to use ClassicalOrthogonalPolynomials?
function lowrankevaluate(fgS::fgST, n::Int, M::Vector{Vector{T}}) where {T, fgST <: SobolevInnerProduct}
    μ = fgS.μ 
    S = fgS.S 
    SS = S
    #D = ApproxFun.Derivative(SS)[1:n, 1:n]
    #SS = rangespace(D)
    expansions = Diagonal(ones(T, n))

    r = 0

    for i in 1:length(M)
        r = r + length(M[i]) 
    end

    U = zeros(T, n, r) 
    #display(MM)
    #display(Pn[MM, 1:n]) 
    k = 1
    for i in 1:length(M)
        
        #display(D)
        #now need to make Funs out of the matrix of expansions 
        for j in 1:n
            f = Fun(SS, expansions[:, j])
            #display(M[i][1:length(M[i])])
            #display(f.(M[i][1:length(M[i])]))
            U[j, k:k + length(M[i]) - 1] = f.(M[i][1:length(M[i])])
        end
        #U[1:n, k:k + length(M[i]) - 1] = expansions[M[i], 1:n]'
        k = k + length(M[i])

        D = ApproxFun.Derivative(SS)
        Dn = D[1:n, 1:n]
        SS = rangespace(D)
        #display(SS)
        
        expansions = Dn*expansions
        
    end

    return U 
end
#fast low-rank evaluation using the three-term recurrence relation
function fastlowrankevaluate(fgS::fgST, n::Int, M::Vector{Vector{T}}) where {T, fgST <: SobolevInnerProduct}
    μ = fgS.μ 
    S = fgS.S 

    
    #the three-term recurrence is all encoded here 
    #xP(x) = P(x)X 
    #xP_k(x) = x_{k - 1, k}P_{k - 1}(x) + x_{k, k}P_k(x) + x_{k + 1, k}P_{k + 1}(x)
    #(zero-indexed)
    #x_{k + 1, k}P_{k + 1}(x) = (x - x_{k, k})P_k(x) - x_{k - 1, k}P_{k - 1}(x)


    SS = S
    #D = ApproxFun.Derivative(SS)[1:n, 1:n]
    #SS = rangespace(D)
    expansions = Diagonal(ones(T, n))

    r = 0

    for i in 1:length(M)
        r = r + length(M[i]) 
    end

    U = zeros(T, n, r) 
    #display(MM)
    #display(Pn[MM, 1:n]) 
    k = 1
    for i in 1:length(M)
        #display(SS)
        X = Multiplication(Fun(x->x), SS)[1:n, 1:n]
        for l in 1:length(M[i])
            #this gives us a basis of OP evaluations in the current space SS
            x = M[i][l]
            #display(x)
            U[1, k + l - 1] = 1 
            U[2, k + l - 1] = ((x - X[1, 1])*U[1, k + l - 1])/X[2, 1]
            for j in 2:n-1 
                U[j + 1, k + l - 1] = ((x - X[j, j])*U[j, k + l - 1] - X[j - 1, j]*U[j - 1, k + l - 1])/X[j + 1, j]
            end
            v = (U[:, k + l - 1])'*expansions 
            U[:, k + l - 1] = v'
        end
        
        k = k + length(M[i])

        D = ApproxFun.Derivative(SS)
        Dn = D[1:n, 1:n]
        SS = rangespace(D)
        
        expansions = Dn*expansions
    end

    return U 
end

function sobolevlowrankupdate(fgS::fgST, R::RT, λ::Vector{Vector{T}}, M::Vector{Vector{T}}) where {T, fgST<:SobolevInnerProduct, RT<:AbstractMatrix{T}} 


    if isa(R.data, HierarchicalMatrix) || isa(R, SobolevHierarchicalMatrix) || isa(R, HierarchicalMatrix) || isa(R. data, SobolevHierarchicalMatrix)
        @assert HierarchicalMatrices.size(R, 1) == HierarchicalMatrices.size(R, 2)
        n = HierarchicalMatrices.size(R, 1)
    else 
        @assert Base.size(R, 1) == Base.size(R, 2) 
        n = Base.size(R, 1)
    end
        
    if isa(R.data, BandedMatrix) || isa(R.data, HierarchicalMatrix)
        U = fastlowrankevaluate(fgS, n, M)
    else 
        U = lowrankevaluate(fgS, n, M)
    end

    k = 1

    for i in 1:length(λ)
        for j in 1:length(λ[i])
            @assert λ[i][j] > 0
            U[:, k] = sqrt(λ[i][j])*U[:, k]
            k = k + 1  
        end 
    end 

    return sobolevlowrankupdate(R, U)
end

function sobolevlowrankupdate(fgS::fgST, R::RT, λ::Vector{Vector{T}}, M::Vector{Vector{T}}) where {T, AT <: AbstractMatrix{T}, fgST <: SobolevInnerProduct, RT <: SobolevHierarchicalMatrix{T, AT}}
    @time U = fastlowrankevaluate(fgS, R.n, M) 

    k = 1

    for i in 1:length(λ)
        for j in 1:length(λ[i])
            @assert λ[i][j] > 0
            U[:, k] = sqrt(λ[i][j])*U[:, k]
            k = k + 1  
        end 
    end 
  
    R1 = sobolevlowrankupdate(R, U) 
    return R1
end

#dense update works
function sobolevlowrankupdate(R::Matrix{T}, U::Matrix{T}) where T 
    #println("Dense update")
    #display(R) 
    #display(U)
    @assert Base.size(R, 1) == Base.size(R, 2)
    @assert Base.size(U, 2) < Base.size(R, 2)
    n = Base.size(R, 1)
    r = Base.size(U, 2)
    B = zeros(T, n + r, n)
    B[1:n, 1:n] = R 
    B[(n + 1):(n + r), 1:n] = U' 

    Q, R1 = qr(B) 

    #need to comb through the matrix now and check for phase shifts

    for i in 1:n 
        if R1[i, i] < 0 
            R1[i, :] = -R1[i, :]
        end 
    end

    return R1
end

function sobolevlowrankupdate(R::UpperTriangular{T, Matrix{T}}, U::Matrix{T}) where T
    #display(size(U))
    #display(size(R))
    @assert Base.size(R, 1) == Base.size(R, 2)
    @assert Base.size(U, 2) < Base.size(R, 2)
    n = Base.size(R, 1)
    r = Base.size(U, 2)
    B = zeros(T, n + r, n)
    B[1:n, 1:n] = R
    B[(n + 1):(n + r), 1:n] = U'
    #B[(n + 1):(n + r), 1:n] = U' 

    Q, R1 = qr(B) 

    for i in 1:n 
        if R1[i, i] < 0 
            R1[i, :] = -R1[i, :]
        end 
    end

    return R1
end
#need to fix this - phase shifts in the QR factorization are screwing everything up
function sobolevlowrankupdate(R::BandedMatrix{T}, U::Matrix{T}) where T 
    n = Base.size(R, 1)
    r = Base.size(U, 1) 

    (l, u) = bandwidths(R)

    #first, we need to get it into almost-banded form
    B = BandedMatrix{T}(zeros(n + r, n), (l + r, u))

    B.data[(r + 1):(l + r + u + 1), :] = R.data 

    #now construct the low-rank part
    I1 = I[1:r, 1:r]
    V = zeros(T, n + r, r)
    V[1:r, 1:r] = I1

    U1 = SemiseparableMatrices.LowRankMatrix(V, U)

    B[1:r, 1:r] = U[1:r, 1:r]

    for i in 1:r 
        B[i:r, u + i] = U[i:r, u + i]
    end

    M = AlmostBandedMatrix(B, U1)
    Q, R1 = SemiseparableMatrices.almostbanded_qr(M)

    return R1
end

function sobolevlowrankupdate(R::UpperTriangular{T, BT}, U::Matrix{T}) where {T, BT <: BandedMatrix{T}}
    @assert Base.size(R, 1) == Base.size(R, 2)
    @assert Base.size(U, 2) < Base.size(R, 2)
    n = Base.size(R, 1)
    r = Base.size(U, 2) 

    (l, u) = bandwidths(R)

    #first, we need to get it into almost-banded form
    B = BandedMatrix{T}(Zeros(n + r, n), (l + r, u))


    B.data[(r + 1):(l + r + u + 1), :] = R.data.data 

    #now construct the low-rank part
    I1 = I[1:r, 1:r]
    V = zeros(T, n + r, r)
    V[1:r, 1:r] = I1

    U1 = SemiseparableMatrices.LowRankMatrix(V, U')

    B[1:r, 1:r] = (U[1:r, 1:r])'

    for i in 1:r 
        B[i:r, u + i] = U[u + i, i:r]
    end

    M = AlmostBandedMatrix(B, U1)

    #need to fix the phase shifts happening in the QR factorization here
    #that is simple enough - just check every diagonal entry of R1 to see if it is negative
    Q, R1 = SemiseparableMatrices.almostbanded_qr(M)

    B1 = R1.data.parent.bands
    U2 = R1.data.parent.fill

    #QR factorization is unique only up to a phase shift - this code corrects for that so that the R output is equal to the Cholesky factor R
    for i in 1:n
        if R1[i, i] < 0 
            B1.data[BandedMatrices.data_rowrange(B1, i)] = -B1.data[BandedMatrices.data_rowrange(B1, i)]
            U2.args[1][i, :] = -U2.args[1][i, :]
        end
    end

    # for i in 1:l 
        
    # end
    # println("R factor:")
    # display(R1)
    # println("Parent:")
    # display(R1.data.parent)
    # display(R1.data.parent.bands)
    # display(R1.data.parent.fill)
    return R1
end

function sobolevlowrankupdate(R::SobolevHierarchicalMatrix{T, AT}, U::Matrix{T}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    #println("Quasiseparable version")
    n = Base.size(U, 1)
    r = Base.size(U, 2) 

    S = zeros(T, n, r)

    sanitize!(R)
    L = hierarchicaladjoint(R)

    for j in 1:r 
        S[:, j] = solve(L, U[:, j])
    end 

    #need to cast I + SS^⊤ as a diagonal plus semiseparable matrix 
    #we must have U = V = S, so the diagonal entries of tril(UV^⊤) + triu(VU^⊤) are twice what they should be 
    d = zeros(T, n) 

    for i in 1:n 
        d[i] = 1 - dot(S[i, :], S[i, :]) 
    end 

    ISST = SpdDpss(Diagonal(d), S, S) 
    #println("I + SS^T construction error")
    #display(norm(Matrix(ISST) - I[1:n, 1:n] - S*S')/norm(I[1:n, 1:n] + S*S'))
    R2 = lrcholesky(ISST) 

    #display(R2)

    R3 = QuasiseparableMatrix(R2) 

    M = qhmul(R3, R)

    return M
end

function sobolevlowrankupdatetest(R::BandedMatrix{T}, U::Matrix{T}) where T 
    R1 = sobolevlowrankupdate(R, U)

    W = Symmetric(R'*R + U*U') 
    R2 = cholesky(W) 

    return (R1 - R2) ./ R2
end

function sobolevlowrankupdatetest(R::SobolevHierarchicalMatrix{T, AT}, U::Matrix{T}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    #println("Quasiseparable version")
    n = Base.size(U, 1)
    r = Base.size(U, 2) 

    S = zeros(T, n, r)

    sanitize!(R)
    L = hierarchicaladjoint(R)

    for j in 1:r 
        S[:, j] = solve(L, U[:, j])
    end 

    #need to cast I + SS^⊤ as a diagonal plus semiseparable matrix 
    #we must have U = V = S, so the diagonal entries of tril(UV^⊤) + triu(VU^⊤) are twice what they should be 
    d = zeros(T, n) 

    for i in 1:n 
        d[i] = 1 - dot(S[i, :], S[i, :]) 
    end 

    ISST = SpdDpss(Diagonal(d), S, S) 
    R2 = lrcholesky(ISST) 
    R3 = QuasiseparableMatrix(R2) 
    M = qhmul(R3, R)

    return M
end

function lrcholeskytest(DUVT::SpdDpss{T}) where T 
    R1 = cholesky(Matrix(DUVT)).U 
    R = Matrix(lrcholesky(DUVT)) 

    return R - R1
end

function lrcholeskytest(T::Type, n::Int, r::Int)
    @assert r < n 

    U = rand(T, n, r)
    V = rand(T, n, r)
    #choose the diagonal entries such that the matrix is strictly diagonally dominant, thus positive definite
    Unorms = zeros(T, r)
    Vnorms = zeros(T, r)
    for j in 1:r 
        Unorms[j] = norm(U[:, j], 1)
        Vnorms[j] = norm(V[:, j], 1)
    end 

    d = zeros(T, n) 

    for i in 1:n 
        d[i] = dot(U[i, :], Vnorms) + dot(V[i, :], Unorms)
    end

    D = Diagonal(d) 

    DUVT = SpdDpss(D, U, V) 

    return lrcholeskytest(DUVT)
end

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
function trilinv(S::SobolevHierarchicalMatrix{T, AT}) where {T, AT<:AbstractHierarchicalMatrix{T}}
    #println("trilinv(SobolevHierarchicalMatrix)")
    L = S.A 
    s = S.s 
    n = S.n

    K = L.assigned 

    @assert K[1, 1] == 3 
    @assert K[1, 2] == 2 && Base.size(L.LowRankMatrixblocks[1, 2].Σ) == (1, 1)
    @assert K[2, 1] == 3
    @assert K[2, 2] == 1 

    #display(K)
    #println("(1, 1) block")
    Linv11 = inv(L.Matrixblocks[1, 1])
    #println("(2, 2) block")
    Linv22 = trilinv(L.HierarchicalMatrixblocks[2, 2])
    #display(typeof(Linv22))
    #println("(2, 1) block")
    Linv21 = -hmul(Linv22, L.Matrixblocks[2, 1])*Linv11
    #display(typeof(Linv21))

    Linv = HierarchicalMatrix(T, 2, 2)

    Linv[Block(1), Block(1)] = Matrix(Linv11)
    Linv[Block(1), Block(2)] = HierarchicalMatrices.LowRankMatrix(zeros(T,s,1), Diagonal(zeros(T,1)), zeros(T, n - s, 1)) 
    Linv[Block(2), Block(1)] = Matrix(Linv21)
    Linv[Block(2), Block(2)] = Linv22 

    #println("Done inversion")

    return SobolevHierarchicalMatrix(Linv, s, n)
end

function trilinv(L::HierarchicalMatrix{T}) where T 
    #println("trilinv(HierarchicalMatrix)")
    Linv = HierarchicalMatrix(T, 2, 2)
    K = L.assigned
    n = HierarchicalMatrices.size(L, 1)
    k = n >> 1

    #display(HierarchicalMatrices.size(L))

    #@assert L.assigned[1, 1] == 1 
    #@assert L.assigned[1, 2] == 2
    #@assert L.assigned[2, 1] == 2
    #@assert L.assigned[2, 2] == 1

    if K[1, 1] == 1
        L11 = L.HierarchicalMatrixblocks[1, 1]
    elseif K[1, 1] == 2 
        L11 = L.LowRankMatrixblocks[1, 1]
    else
        L11 = L.Matrixblocks[1, 1]
    end  

    # if K[1, 2] == 1
    #     L12 = L.HierarchicalMatrixblocks[1, 2]
    # elseif K[1, 2] == 2 
    #     L12 = L.LowRankMatrixblocks[1, 2]
    # else
    #     L12 = L.Matrixblocks[1, 2]
    # end  

    if K[2, 1] == 1
        L21 = L.HierarchicalMatrixblocks[2, 1]
    elseif K[2, 1] == 2 
        L21 = L.LowRankMatrixblocks[2, 1]
    else
        L21 = L.Matrixblocks[2, 1]
    end  

    if K[2, 2] == 1
        L22 = L.HierarchicalMatrixblocks[2, 2]
    elseif K[2, 2] == 2 
        L22 = L.LowRankMatrixblocks[2, 2]
    else
        L22 = L.Matrixblocks[2, 2]
    end  

    Linv11 = trilinv(L11)
    Linv22 = trilinv(L22)

    #display(Base.size(L21))

    #println("Blocks:")
    #display(typeof(Linv11))
    #display(typeof(Linv22))

    Linv[Block(1), Block(1)] = Linv11
    Linv[Block(1), Block(2)] = HierarchicalMatrices.LowRankMatrix(zeros(T,k,1), Diagonal(zeros(T,1)), zeros(T, k, 1)) 
    #this line is slow - need to fix it
    Linv[Block(2), Block(1)] = -hmul(hmul(Linv22, L21), Linv11)
    #@time Linv[Block(2), Block(1)] = -Linv22*L21*Linv11
    Linv[Block(2), Block(2)] = Linv22

    #println("Recurse up")

    return Linv
end

function trilinv(L::Matrix{T}) where T 
    return inv(L)
end

dprr_blocks = Int[]

function hierarchicaldiagonalplusrankr(S1::Matrix{T}) where T 
    n = Base.size(S1, 1)
    r = Base.size(S1, 2)
    k = n >> 1

    #display(n)
    #display(r)

    M = HierarchicalMatrix(T, 2, 2)

    global dprr_blocks
    push!(dprr_blocks, k)

    Sp = parent(S1)
    #M11 = Sp[1:k, 1:k]
    #M12 = Sp[1:k, k+1:n]
    #M21 = Sp[k+1:n, 1:k]
    #M22 = Sp[k+1:n, k+1:n]

    F = psvdfact(S1)

    U = F[:U]
    Σ = Diagonal(F[:S])
    V = F[:V]
    U1 = U[1:k, :]
    U2 = U[(k + 1):n, :]

    #display(typeof(Σ))

    if k > STATICBLOCKSIZE(T)
        M[Block(1), Block(1)] = hierarchicaldiagonalplusrankrstep(U1, Σ)
        M[Block(1), Block(2)] = HierarchicalMatrices.LowRankMatrix(U1, Σ*Σ, U2)
        M[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(U2, Σ*Σ, U1)
        M[Block(2), Block(2)] = hierarchicaldiagonalplusrankrstep(U2, Σ)
    end

    return M
end
#is Σ a Vector{T}?
function hierarchicaldiagonalplusrankrstep(U::Matrix{T}, Σ::Diagonal{T, Vector{T}}) where T 
    println("Recurse down")
    n = Base.size(U, 1)
    r = Base.size(U, 2)
    k = n >> 1

    U1 = U[1:k, :]
    U2 = U[(k + 1):n, :]

    M = HierarchicalMatrix(T, 2, 2)

    if k > STATICBLOCKSIZE(T)
        M11 = hierarchicaldiagonalplusrankrstep(U1, Σ)
        M12 = HierarchicalMatrices.LowRankMatrix(U1, Σ*Σ, U2)
        M21 = HierarchicalMatrices.LowRankMatrix(U2, Σ*Σ, U1)
        M22 = hierarchicaldiagonalplusrankrstep(U2, Σ)

        M[Block(1), Block(1)] = M11 
        M[Block(1), Block(2)] = M12 
        M[Block(2), Block(1)] = M21 
        M[Block(2), Block(2)] = M22
    else 
        M[Block(1), Block(1)] = Matrix(U1*Σ*Σ*U1' + I[1:k, 1:k])
        M[Block(1), Block(2)] = Matrix(U1*Σ*Σ*U2')
        M[Block(2), Block(1)] = Matrix(U2*Σ*Σ*U1')
        M[Block(2), Block(2)] = Matrix(U2*Σ*Σ*U2' + I[(k + 1):n, (k + 1):n])
    end

    println("Recurse up")

    return M
end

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
        #display(D)
        #display(Dn)
        #display(expansions)
        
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
            #display(U[:, k + l - 1])
            #display(expansions)
            #now need to multiply by the differentiation matrix to get the proper evaluations
            v = (U[:, k + l - 1])'*expansions 
            U[:, k + l - 1] = v'
            #display(U[:, k + l - 1])
        end
        
        k = k + length(M[i])

        D = ApproxFun.Derivative(SS)
        Dn = D[1:n, 1:n]
        SS = rangespace(D)
        #display(SS)
        
        expansions = Dn*expansions
        #display(expansions)   
    end

    return U 
end

function sobolevlowrankupdate(fgS::fgST, R::RT, M::Vector{Vector{T}}) where {T, fgST<:SobolevInnerProduct, RT<:AbstractMatrix{T}} 
    # if isa(R, UpperTriangular) 
    #     R = R.data 
    # end 

    println("Filter")

    if isa(R.data, HierarchicalMatrix) || isa(R, SobolevHierarchicalMatrix) || isa(R, HierarchicalMatrix) || isa(R. data, SobolevHierarchicalMatrix)
        @assert HierarchicalMatrices.size(R, 1) == HierarchicalMatrices.size(R, 2)
        n = HierarchicalMatrices.size(R, 1)
    else 
        @assert Base.size(R, 1) == Base.size(R, 2) 
        n = Base.size(R, 1)
    end
        
    if isa(R.data, BandedMatrix) || isa(R.data, HierarchicalMatrix)
        #println("Structured")
        U = fastlowrankevaluate(fgS, n, M)
        #U1 = lowrankevaluate(fgS, n, M)
        #println("Evaluations:")
        #display(U)
        #display(U1)
        #display((U - U1)./U)
    else 
        #println("Dense")
        U = lowrankevaluate(fgS, n, M)
    end

    return sobolevlowrankupdate(R, U)
end

function sobolevlowrankupdate(fgS::fgST, R::RT, M::Vector{Vector{T}}) where {T, AT <: AbstractMatrix{T}, fgST <: SobolevInnerProduct, RT <: SobolevHierarchicalMatrix{T, AT}}
    #println("SobolevHierarchicalMatrix")
    @time U = fastlowrankevaluate(fgS, R.n, M) 
    #U1 = lowrankevaluate(fgS, R.n, M)
    #println("Low-rank evaluation error:")
    #display(norm(U - U1)/norm(U1))
    println("Starting hierarchical low-rank update")
    R1 = sobolevlowrankupdate(R, U) 
    return R1
end

#dense update works
function sobolevlowrankupdate(R::Matrix{T}, U::Matrix{T}) where T 
    println("Dense update")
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
#banded update works
# function sobolevlowrankupdate(R::BandedMatrix{T}, U::Matrix{T}) where T
#     println("Check")
#     n = Base.size(R, 1)
#     r = Base.size(U, 2) 

#     (l, u) = bandwidths(R)

#     #first, we need to get it into almost-banded form
#     B = BandedMatrix{T}(zeros(n + r, n), (l + r, u))

#     #B = BandedMatrices.similar(R, T, n + r, n, l + r, u)
#     #display(R.data)

#     B.data[(r + 1):(l + r + u + 1), :] = R.data 

#     #now construct the low-rank part
#     I1 = I[1:r, 1:r]
#     V = zeros(T, n + r, r)
#     V[1:r, 1:r] = I1

#     #display(B)
#     #display(U)

#     U1 = SemiseparableMatrices.LowRankMatrix(V, U')
#     display(U1)

#     B[1:r, 1:r] = (U[1:r, 1:r])'

#     display(U)
#     display(B)

#     for i in 1:r 
#         B[i, r:u+i] = (U[r:u+i, i])'
#     end

#     display(B)

#     M = AlmostBandedMatrix(B, U1)

#     display(M)

#     #Q, R1 = InfiniteLinearAlgebra.adaptiveqr(M)
#     #SemiseparableMatrices.AlmostBandedLayout()
#     #println(MemoryLayout(M))

#     Q, R1 = SemiseparableMatrices.almostbanded_qr(M)

#    # Q1 = Matrix(Q)
#     #R2 = Matrix(R1)
#     #M1 = Matrix(M)

#     #display(Q1*R2 - M1)
#     #display(InfiniteLinearAlgebra.AdaptiveQRData(MemoryLayout(M), M))

#     #display(B)
#     #display(U)
#     #display(M)

#     #display(B.data)

#     #display(B)
#     #display(R)

#     # for i in 1:l 
        
#     # end
#     display(R1)
#     display(R1'*R1)
#     return R1
# end
#need to fix this - phase shifts in the QR factorization are screwing everything up
function sobolevlowrankupdate(R::BandedMatrix{T}, U::Matrix{T}) where T 
    n = Base.size(R, 1)
    r = Base.size(U, 1) 

    (l, u) = bandwidths(R)

    #first, we need to get it into almost-banded form
    B = BandedMatrix{T}(zeros(n + r, n), (l + r, u))

    #B = BandedMatrices.similar(R, T, n + r, n, l + r, u)
    #display(R.data)

    B.data[(r + 1):(l + r + u + 1), :] = R.data 

    #now construct the low-rank part
    I1 = I[1:r, 1:r]
    V = zeros(T, n + r, r)
    V[1:r, 1:r] = I1

    #display(B)
    #display(U)

    U1 = SemiseparableMatrices.LowRankMatrix(V, U)
    #display(U1)

    B[1:r, 1:r] = U[1:r, 1:r]

    for i in 1:r 
        B[i:r, u + i] = U[i:r, u + i]
    end

    M = AlmostBandedMatrix(B, U1)

    #display(M)

    #Q, R1 = InfiniteLinearAlgebra.adaptiveqr(M)
    #SemiseparableMatrices.AlmostBandedLayout()
    #println(MemoryLayout(M))

    Q, R1 = SemiseparableMatrices.almostbanded_qr(M)

   # Q1 = Matrix(Q)
    #R2 = Matrix(R1)
    #M1 = Matrix(M)

    #display(Q1*R2 - M1)
    #display(InfiniteLinearAlgebra.AdaptiveQRData(MemoryLayout(M), M))

    #display(B)
    #display(U)
    #display(M)

    #display(B.data)

    #display(B)
    #display(R)

    # for i in 1:l 
        
    # end
    return R1
end

function sobolevlowrankupdate(R::UpperTriangular{T, BT}, U::Matrix{T}) where {T, BT <: BandedMatrix{T}}
    #println("Check2")
    #println("Inputs:")
    #display(R)
    #display(U)
    @assert Base.size(R, 1) == Base.size(R, 2)
    @assert Base.size(U, 2) < Base.size(R, 2)
    n = Base.size(R, 1)
    r = Base.size(U, 2) 

    (l, u) = bandwidths(R)

    #first, we need to get it into almost-banded form
    B = BandedMatrix{T}(zeros(n + r, n), (l + r, u))

    #B = BandedMatrices.similar(R, T, n + r, n, l + r, u)
    #display(R.data)
    #display(R.data.data)


    B.data[(r + 1):(l + r + u + 1), :] = R.data.data 

    #now construct the low-rank part
    I1 = I[1:r, 1:r]
    V = zeros(T, n + r, r)
    V[1:r, 1:r] = I1

    #display(B)
    #display(U)

    U1 = SemiseparableMatrices.LowRankMatrix(V, U')
    #display(U1)

    B[1:r, 1:r] = (U[1:r, 1:r])'

    for i in 1:r 
        B[i:r, u + i] = U[u + i, i:r]
    end

    M = AlmostBandedMatrix(B, U1)

    #display(M)

    #Q, R1 = InfiniteLinearAlgebra.adaptiveqr(M)
    #SemiseparableMatrices.AlmostBandedLayout()
    #println(MemoryLayout(M))
    #need to fix the phase shifts happening in the QR factorization here
    #that is simple enough - just check every diagonal entry of R1 to see if it is negative
    Q, R1 = SemiseparableMatrices.almostbanded_qr(M)

   # Q1 = Matrix(Q)
    #R2 = Matrix(R1)
    #M1 = Matrix(M)

    #display(Q1*R2 - M1)
    #display(InfiniteLinearAlgebra.AdaptiveQRData(MemoryLayout(M), M))

    #display(B)
    #display(U)
    #display(M)

    #display(B.data)

    #display(B)
    #display(R)

    B1 = R1.data.parent.bands
    U2 = R1.data.parent.fill

    # display(B1)

    # println("Data corresponding to row 2:")
    # display(BandedMatrices.data_rowrange(B1, 2))
    # display(B1.data[BandedMatrices.data_rowrange(B1, 2)])
    # display(U2.args)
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
#need to implement a lot of HODLR matrix operations for this
function sobolevlowrankupdate(R::HierarchicalMatrix{T}, U::Matrix{T}) where T 
    n = Base.size(U, 2)
    r = Base.size(U, 1)
    #we want to work with a lower triangular L, as in Gill et al. [1974]
    sanitize!(R)
    #steps: 
    #take R^{-⊤}
    #println("Size:")
    #display(HierarchicalMatrices.size(R))
    Radj = hierarchicaladjoint(R)
    #println("Size:")
    #display(HierarchicalMatrices.size(Radj))
    #take the product S = R^{-T}U (this has already been done in the code for HierarchicalSymmetricTpH.jl)
    Linv = hierarchicaltriangularinverse(Radj)
    display(norm(Linv - inv(Matrix(Radj))))
    #println("Size:")
    #display(HierarchicalMatrices.size(Linv))
    #display(Base.size(U))
    S = hmul(Linv, Matrix(U'))
    S1 = Matrix(Linv)*Matrix(U')
    display(norm(S - S1))

    #display(S)

    # R1 = exchange!(Radj)

    # S = zeros(T, n, r)
    # for j in 1:r
    #     S[j, :] = solve(R1, exchange!(U[j, :]))
    # end
    #cast I + SS^⊤ as a HODLR matrix
    #this works correctly
    ISST = hierarchicaldiagonalplusrankr(S)
    #display(ISST)
    #display(ISST - I[1:n, 1:n] - Matrix(S)*Matrix(S'))
    display(norm(ISST - I[1:n, 1:n] - Matrix(S)*Matrix(S')))
    #take its hierarchical Cholesky factorization (this has already been done somewhere)
    #this works correctly too
    R2 = HierarchicalMatrices.hierarchicalcholesky(ISST)
    #display(Matrix(R2')*Matrix(R2) - ISST)
    display(norm(Matrix(R2')*Matrix(R2) - ISST))
    sanitize!(R2)

    #display(R2)

    #display(R)

    #display(R)
    #display(R2)

    #plothmat(R2)

    #display(hmul(R, R2))

    display(norm(hmul(R, R2) - Matrix(R)*Matrix(R2))/norm(Matrix(R)*Matrix(R2)))

    #display(Matrix(R)*Matrix(R2))

    display(hmul(R, R2) - Matrix(R)*Matrix(R2))

    #heatmap(hmul(R, R2))

    #plothmat(hmul(R, R2))

    return hmul(R, R2)

    #plothmat(R2)
end

function sobolevlowrankupdate(R1::Matrix{T}, R::HierarchicalMatrix{T}, U::Matrix{T}) where T 
    @assert blocksize(R) == (2, 2)

    U1 = U*(U'[:, 1:size(R1, 2)])
end
#
function sobolevlowrankupdate(R::SobolevHierarchicalMatrix{T, AT}, U::Matrix{T}) where {T, AT<:AbstractHierarchicalMatrix{T}}
    println("Hierarchical version")
    n = Base.size(U, 2)
    r = Base.size(U, 1)

    sanitize!(R)
    Radj = hierarchicaladjoint(R)
    Linv = trilinv(Radj)
    S = hmul(Linv, Matrix(U'))
    ISST = hierarchicaldiagonalplusrankr(S)
    R2 = sobolevhierarchicalcholesky(ISST)
    sanitize!(R2)

    return hmul(R, R2)
end
#this finally executes to completion, but is severely erroneous... why?
#investigate this tomorrow
function sobolevlowrankupdate(R::SobolevHierarchicalMatrix{T, AT}, U::Matrix{T}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    #println("Quasiseparable version")
    n = Base.size(U, 1)
    r = Base.size(U, 2) 

    S = zeros(T, n, r)

    sanitize!(R)
    L = hierarchicaladjoint(R)
    #this third step is problematic: what is going on here?
    #@time Linv = trilinv(Radj) 
    #can replace this with solve()
    #println("Triangular inverse error:")
    #display(norm(Matrix(Linv) - inv(Matrix(R)'))/norm(inv(Matrix(R)')))
    #display(Linv.n)
    #display(Base.size(U))
    #can replace this with solve() too
    #@time S = hmul(Linv, U)

    for j in 1:r 
        S[:, j] = solve(L, U[:, j])
    end 

    #println("S error:")
    #display(norm(S - S1)/norm(S))

    #println("First multiplication error:")
    #display(norm(Matrix(S) - Matrix(Linv)*Matrix(U))/norm(Matrix(Linv)*Matrix(U)))

    #println("Checkpoint")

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

    #println("QuasiseparableMatrix cast error:")
    #display(norm(Matrix(R2) - Matrix(R3))/norm(Matrix(R2)))
    #final multiplication is correct
    #println("qhmul")
    #display(R)
    #display(R3)
    #println("Result:")
    M = qhmul(R3, R)

    #println("Returning:")
    #println("Final multiplication error:")
    #display(norm(Matrix(M.A) - Matrix(R)*Matrix(R3))/norm(Matrix(R)*Matrix(R3)))
    #display(Matrix(R)*Matrix(R3))

    #println("Finished low-rank update")

    return M
end

function sobolevlowrankupdatetest(R::BandedMatrix{T}, U::Matrix{T}) where T 
    R1 = sobolevlowrankupdate(R, U)

    W = Symmetric(R'*R + U*U') 
    R2 = cholesky(W) 

    return (R1 - R2) ./ R2
end

function sobolevlowrankupdatetest(R::SobolevHierarchicalMatrix{T, AT}, U::Matrix{T}) where {T, AT<:AbstractHierarchicalMatrix{T}} 
    println("Quasiseparable version")
    n = Base.size(U, 1)
    r = Base.size(U, 2) 

    Rs = SobolevHierarchicalMatrix(R.A, R.s, R.n)

    sanitize!(R)

    println("Test 0:")
    display(R.A - Rs.A)
    println("Test 1:")
    Radj = hierarchicaladjoint(R)
    RadjM = Matrix(R.A)'
    display(RadjM - Matrix(Radj.A))

    println("Test 2:")
    Linv = trilinv(Radj) 
    LinvM = inv(RadjM)
    display(LinvM - Matrix(Linv.A))
    #display(Linv.n)
    #display(Base.size(U))
    println("Test 3:")
    S = hmul(Linv, U)
    #println(typeof(S))
    SM = LinvM*U
    display(SM - S)

    #need to cast I + SS^⊤ as a diagonal plus semiseparable matrix 
    #we must have U = V = S, so the diagonal entries of tril(UV^⊤) + triu(VU^⊤) are twice what they should be 
    println("Test 4:")
    d = zeros(T, n) 

    for i in 1:n 
        d[i] = 1 - dot(S[i, :], S[i, :]) 
    end 

    ISST = SpdDpss(Diagonal(d), S, S) 

    display(Matrix(ISST) - I[1:n, 1:n] - S*S')

    R2 = lrcholesky(ISST) 

    display(Matrix(ISST) - Matrix(R2)'*Matrix(R2))

    println("Test 5:")

    R3 = QuasiseparableMatrix(R2) 

    #display(Matrix(R3)) 
    #display(Matrix(R2))
    #display(R2.D)
    #display(R3.D)
    display(Matrix(R3) - Matrix(R2))

    display("Final multiplication")
    #only the last multiplication is incorrect
    #display(qhmul(R, R3))
    #display(Matrix(R.A)*Matrix(R3))
    M = qhmul(R3, R)

    println("Test 6:")
    display((Matrix(M.A) - Matrix(R3)*Matrix(R.A))./(Matrix(R3)*Matrix(R.A)))
    println("Test 7:")

    display(Matrix(M.A)'*Matrix(M.A) - Matrix(R.A)'*Matrix(R.A) - U*U')

    display(Matrix(M.A) - cholesky(Symmetric(Matrix(R.A)'*Matrix(R.A) + U*U')).U)
    display(norm(Matrix(M.A) - cholesky(Symmetric(Matrix(R.A)'*Matrix(R.A) + U*U')).U)/norm(cholesky(Symmetric(Matrix(R.A)'*Matrix(R.A) + U*U')).U))

    return ((Matrix(M.A) - Matrix(R3)*Matrix(R.A))./(Matrix(R3)*Matrix(R.A)))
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

#R = brand(2000, 2000, 3, 3)
#U = randn(Float64, 4, 2000)
#@time Q, R1 = sobolevlowrankupdate(R, U)
#display(R'*R + U'*U - R1'*R1)
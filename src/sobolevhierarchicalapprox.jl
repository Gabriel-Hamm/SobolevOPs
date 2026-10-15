using ApproxFun, BandedMatrices, FastTransforms, HierarchicalMatrices, LinearAlgebra, LowRankApprox, Plots, PyPlot

import HierarchicalMatrices: HierarchicalMatrix
import Base.*

function HierarchicalMatrix(A::AbstractMatrix{T}; min_block::Int) where T
    n = Base.size(A, 1)
    k = n >> 1
    Ap = parent(A)
    A11 = Ap[1:k, 1:k]
    A12 = Ap[1:k, k+1:n]
    A21 = Ap[k+1:n, 1:k]
    A22 = Ap[k+1:n, k+1:n]

    M = HierarchicalMatrix(T,2,2)

    if k > STATICBLOCKSIZE(T) # Force DTT to have same recursion level as Hw
        F = psvdfact(A12; rtol=normest(A)^(1/8)*eps(T))
        r = Base.size(F.U, 2)
        if 2r < k
            U = F[:U]
            Σ = Diagonal(F[:S])
            V = F[:V]
            L = HierarchicalMatrices.LowRankMatrix(U, Σ, V)
            M[Block(1), Block(1)] = HierarchicalMatrix(A11; min_block = STATICBLOCKSIZE(T))
            M[Block(1), Block(2)] = L
            M[Block(2), Block(1)] = HierarchicalMatrices.LowRankMatrix(V, Σ, U)
            #DTTh[Block(2), Block(1)] = zeros(n, n) -> upper line sets lower triangular part of DTT to show zero rank
            M[Block(2), Block(2)] = HierarchicalMatrix(A22; min_block = STATICBLOCKSIZE(T))
            return M
        end
    end
    M[Block(1), Block(1)] = Matrix(A11)
    M[Block(1), Block(2)] = Matrix(A12)
    M[Block(2), Block(1)] = Matrix(A12')
    M[Block(2), Block(2)] = Matrix(A22)

    return M
end

function SobolevHierarchicalMatrix(A::AbstractMatrix{T}, s::Int; min_block::Int) where T 
    n = Base.size(A, 1)
    Ap = parent(A)
    A11 = Ap[1:s, 1:s]
    A12 = Ap[1:s, s+1:n]
    A21 = Ap[s+1:n, 1:s]
    A22 = Ap[s+1:n, s+1:n]

    M = HierarchicalMatrix(T,2,2)

    M[Block(1),Block(1)] = Matrix(A11)
    M[Block(1),Block(2)] = Matrix(A12)
    M[Block(2),Block(1)] = Matrix(A12')
    M[Block(2),Block(2)] = HierarchicalMatrix(A22; min_block = STATICBLOCKSIZE(T))

    return SobolevHierarchicalMatrix(M, s, n)
end

function normest(A::AbstractMatrix{T}) where T 
    n = size(A, 2)
    v = randn(T, n)

    return norm(A*v, 2)/norm(v, 2)
end

function precomputemoments(n::Int) 
    N = 2*n - 1
    
    S = Jacobi(0.123, 0.456)

    p = j->Fun(S, [zeros(j); 1.0])

    w0 = Fun(x->1+2x^2+x^4, S)

    w1 = Fun(x->exp(x)*log(x + 2), S)

    w = threshold!([sum(p(j)*w0*p(k)) + sum(p(j)'*w1*p(k)') for j in 0:N-1, k in 0:2], 1000eps())

    return w
end

function sobolevhierarchicalapprox(T::Type, fgS::SobolevInnerProduct, n::Int) 
    W = SobolevGramMatrix(T, fgS, n)
    s = totalorder(fgS)
    #display(W)
    HW = SobolevHierarchicalMatrix(W.W, s; min_block=STATICBLOCKSIZE(T))

    #display((Matrix(HW.A) - W)./W)

    HR = sobolevhierarchicalcholesky(HW)

    return HW, HR
end

function hierarchicalapprox(T::Type, fgS::SobolevInnerProduct, n::Int) 
    W = SobolevGramMatrix(T, fgS, n)
    HW = HierarchicalMatrix(W.W; min_block=STATICBLOCKSIZE(T))
    HR = HierarchicalMatrices.hierarchicalcholesky(HW)

    #display((Matrix(HW) - W)./W)

    R = cholesky(W.W).U 

    #display((Matrix(HR) - R)./R)

    return HW, HR, W, R
end

function main(w::Matrix{T}) where T
    n = 4096
    N = 2*n-1
    #T = Float64

    S = Jacobi(0.123, 0.456)

    p = j->Fun(S, [zeros(j); 1.0])

    #println("Start")

    @time X = Multiplication(Fun(x->x), S)[1:N, 1:N]
    #println("Checkpoint -1")
    #WD = threshold!([sum(p(j)*w0*p(k)) + sum(p(j)'*w1*p(k)') for j in 0:n-1, k in 0:n-1], 1000eps())

    #println("Checkpoint 1")

    @time W = SobolevGramMatrix(w, X)

    #println("Checkpoint 2")

    #display(W)
    @time HW = SobolevHierarchicalMatrix(W.W; min_block=STATICBLOCKSIZE(T))

    #display(Matrix(HW) - W.W)
    #display(norm(Matrix(HW) - W.W)/norm(W.W))
    #println("Rank:")
    #println(meanrank(HW))

    return HW
end

function meanrank(H::HierarchicalMatrix)
    @assert blocksize(H) == (2, 2)
    M = H.assigned
    meanrank(H, Val(M[1, 1]), Val(M[1, 2]), Val(M[2, 2]))
end

function meanrank(H::HierarchicalMatrix, ::Val{1}, ::Val{2}, ::Val{1})
    return [(meanrank(H.HierarchicalMatrixblocks[1, 1]) + meanrank(H.HierarchicalMatrixblocks[2, 2])) / 2; rank(H.LowRankMatrixblocks[1, 2])]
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

function plot() 
    errs = [1.390604462388085e-13, 1.1082749476009219e-11, 2.724786144369888e-9, 5.039336685238457e-7]
    ranks = [64.0 19.375 22.25 30.0 37.0; 64.0 19.375 14.75 15.0 15.0; 64.0 19.375 9.0 9.5 9.0; 64.0 19.375 5.5 5.5 6.0]
    #time at n = 1024 for each of four rtols: normest(A)^(1/4)*eps(T), 1/2, 3/4, 1 respectively
    t = [0.320620, 0.293424, 0.316756, 0.293915]
    #time for only the matrix construction
    t2 = [0.038438, 0.022037, 0.021812, 0.021127]
    #time at A^(1/2)*eps(T) rtol
    nn = [256, 512, 1024, 2048, 4096]
    #full program
    t21 = [0.165637, 0.255838, 0.314501, 0.665269, 2.477164]
    #matrix construction only
    t22 = [0.003680, 0.010725, 0.022584, 0.058199, 0.205735]

    #PyPlot.plot(nn, t22)

    trend1 = nn -> nn^2

    PyPlot.figure(1)
    PyPlot.clf()
    PyPlot.loglog(nn, t22)
    PyPlot.loglog(nn, trend1.(nn).*(t22[end]/trend1(nn[end])), "k")
    PyPlot.xlabel("\$n\$")
    PyPlot.ylabel("Calculation Time (s)")
    PyPlot.legend(["Hierarchical Approximation","\$\\mathcal{O}(n^2)\$"])
    PyPlot.grid(true)
    PyPlot.savefig("sobolevhierarchicalapproxtime.png", bbox_inches="tight")
end

plot()
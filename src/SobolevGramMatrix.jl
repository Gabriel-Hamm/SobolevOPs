#gramsubmatrix() has hopefully been fixed now
using FastTransforms, LinearAlgebra, BandedMatrices, Plots, PyPlot

import FastTransforms: AbstractGramMatrix, size, getindex, bandwidths, MemoryLayout, rowsupport, colsupport, cholesky, fastcholesky!, pochhammer

struct SobolevGramMatrix{T, s, WT <: AbstractMatrix{T}, XT <: AbstractMatrix{T}} <: AbstractGramMatrix{T}
    W::WT
    X::XT
    function SobolevGramMatrix{T, s, WT, XT}(W::WT, X::XT) where {T, s, WT, XT}
        if !(s isa Integer)
            throw(ArgumentError("Total Sobolev order $s must be an integer."))
        end
        if s < 0
            throw(ArgumentError("Total Sobolev order $s must be non-negative."))
        end
        if Base.size(W) ≠ Base.size(X)
            throw(ArgumentError("Cannot construct a SobolevGramMatrix with W and X of different sizes."))
        end
        if !issymmetric(W)
            throw(ArgumentError("Cannot construct a SobolevGramMatrix with a nonsymmetric W."))
        end
        if bandwidths(X) ≠ (1, 1)
            throw(ArgumentError("Cannot construct a SobolevGramMatrix with a nontridiagonal X."))
        end
        new{T, s, WT, XT}(W, X)
    end
end

SobolevGramMatrix(W::WT, X::XT, s) where {T, WT <: AbstractMatrix{T}, XT <: AbstractMatrix{T}} = SobolevGramMatrix{T, s, WT, XT}(W, X)
SobolevGramMatrix(W::WT, X::XT, s, b) where {T, WT <: AbstractMatrix{T}, XT <: AbstractMatrix{T}} = SobolevGramMatrix{T, s, WT, XT}(W, X)

@inline size(G::SobolevGramMatrix) = Base.size(G.W)
@inline getindex(G::SobolevGramMatrix, i::Integer, j::Integer) = G.W[i, j]
@inline bandwidths(G::SobolevGramMatrix) = bandwidths(G.W)
@inline MemoryLayout(G::SobolevGramMatrix) = MemoryLayout(G.W)
@inline rowsupport(G::SobolevGramMatrix, j) = rowsupport(MemoryLayout(G), G.W, j)
@inline colsupport(G::SobolevGramMatrix, j) = colsupport(MemoryLayout(G), G.W, j)
@inline totalorder(G::SobolevGramMatrix{T, s}) where {T, s} = s

function threshold!(A::AbstractArray, ϵ)
    for i in eachindex(A)
        if abs(A[i]) < ϵ A[i] = 0 end
    end
    A
end

function threshold!(a::T, ϵ) where T <: Real 
    if abs(a) < ϵ
        a = 0 
    end 
    a
end 

"""
    SobolevGramMatrix(w::AbstractMatrix, X::AbstractMatrix)

Construct a `SobolevGramMatrix` of total order s from its first s+1 columns in w
and the multiplication operator X. The recurrence is built from a collection of
auxiliary matrices that satisfy, in infinite dimensions:
```math
    XᵀW[1] - W[1]X = W[2],
    XᵀW[2] - W[2]X = W[3],
      ⋮         ⋮      ⋮
    XᵀW[s] - W[s]X = W[s+1],
    XᵀW[s+1] - W[s+1]X = 0.
```
Thus, w and X must have leading dimensions 2n-1.
"""
function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int; classical=false, diag=false, auto=true)
    N = 2*n - 1
    #this keyword stuff works
    if classical || diag 
        auto = false 
    end 

    if auto 
        #automatically determine keyword values
        if isa(fgS.μ, Diagonal) 
            diag = true 
        else 
            diag = false 
        end

        if isclassical(fgS) 
            classical = true 
        else 
            classical = false 
        end
    end

    if classical 
        #println("Classical")
    else 
        #println("Not classical")
    end 

    if diag 
        #println("Diagonal")
    else 
        #println("Not diagonal")
    end

    return SobolevGramMatrix(T, fgS, n, Val(classical), Val(diag))

    # println("Start")
    # if isa(fgS.μ, Diagonal) 
    #     println("Diagonal")
    #     return SobolevGramMatrix(T, fgS, n, true)
    # else 
    #     @time w = gramsubmatrix(fgS, 0, N - 1, 0, totalorder(fgS)) 
    #     #display(typeof(w))
    #     #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1)
    #     X = Multiplication(Fun(x->x), fgS.S)[1:N, 1:N]
    #     @time W = SobolevGramMatrix(w, X)
    #     return W
    # end
end

function SobolevGramMatrix(moments::Matrix{Vector{T}}, S::ST, n::Int; classical=false, diag=false, auto=true) where {T, ST <: Space}
    N = 2*n - 1
    #this keyword stuff works
    if classical || diag 
        auto = false 
    end 

    if auto 
        #automatically determine keyword values
        if isa(moments, Diagonal) 
            diag = true 
        else 
            diag = false 
        end

        if isclassical(S) 
            classical = true 
        else 
            classical = false 
        end
    end

    if classical 
        #println("Classical")
    else 
        #println("Not classical")
    end 

    if diag 
        #println("Diagonal")
    else 
        #println("Not diagonal")
    end

    return SobolevGramMatrix(moments, S, n, Val(classical), Val(diag)) 
end

function SobolevGramMatrix(moments::Matrix{T}, S::ST, n::Int; classical=false, diag=false, auto=true) where {T, ST <: Space}
    N = 2*n - 1
    #this keyword stuff works

    if classical || diag 
        auto = false 
    end 

    if auto 
        #automatically determine keyword values
        classical = false
        diag = false
    end

    #@assert !classical

    if classical 
        #println("Classical")
    else 
        #println("Not classical")
    end 

    if diag 
        #println("Diagonal")
    else 
        #println("Not diagonal")
    end

    return SobolevGramMatrix(moments, S, n, Val(classical), Val(diag)) 
end

#===============================================================#
#the first two cases now have successful moment versions
function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, ::Val{false}, ::Val{false}) 
    #println("Case 1")
    N = 2*n - 1
    w = gramsubmatrix(fgS, 0, N - 1, 0, totalorder(fgS)) 
    #second time
    @time W = SobolevGramMatrix(w, fgS.S, n, Val(false), Val(false))

    return W
    #display(typeof(w))
    #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1)
    
end

function SobolevGramMatrix(moments::Matrix{T}, S::ST, n::Int, ::Val{false}, ::Val{false}) where {T, ST <: Space}
    N = 2*n - 1
    X = Multiplication(Fun(x->x), S)[1:N, 1:N]
    #third time
    @time W = SobolevGramMatrix(moments, X)

    return W
end

function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, ::Val{false}, ::Val{true}) 
    #println("Case 2") 
    return SobolevGramMatrix(moments, S, n, Val(false), Val(true))
end

function SobolevGramMatrix(moments::Matrix{T}, S::ST, n::Int, ::Val{false}, ::Val{true}) where {T, ST <: Space} 
    @time W = SobolevGramMatrix(moments, S, n, Val(false), Val(false))
    return W
end

function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, ::Val{true}, ::Val{false}) 
    #println("Case 3")

    moments = computemoments2(T, fgS, n) 
    S = fgS.S 

    @time W = SobolevGramMatrix(moments, S, n, Val(true), Val(false))

    return W
end
#this is the longest and most complicated of the recurrences
#but we did write it out
#but is this quite right? need to check this theoretically
function SobolevGramMatrix(moments::Matrix{Vector{T}}, S::ST, n::Int, ::Val{true}, ::Val{false}) where {T, ST <: Space}
    #the classical non-diagonal code goes here
    N = 2*n - 1
    #display(moments)

    s = totalorder(moments)

    #s = 2*Base.size(moments, 2) - 2

    W = zeros(T, n, n)
    Wpq = zeros(T, n, n) 

    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    for t in 0:s 
        Dt = ApproxFun.Derivative(S, t)
        St = rangespace(Dt)
        Dtn = Dt[1:N, 1:N]

        XP = Multiplication(Fun(x->x), St)[1:N, 1:N]

        dp = zeros(T, n, n)

        for j in 1:t
            dp[j] = 0 
        end 

        for j in t+1:n 
            dp[j] = Dtn[j - t, j]
        end

        for u in 0:s-t
            Du = ApproxFun.Derivative(S, u) 
            Su = rangespace(Du)
            Dun = Du[1:N, 1:N]

            XQ = Multiplication(Fun(x->x), Su)[1:N, 1:N] 
            if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1)
                #display((t, u))
                #println("Adding term!")
                #display(moments[t + 1, u + 1])
                # if t == u 
                #     println("Testing diagonal terms:")
                #     Wpq = SobolevGramMatrix(moments[t + 1, u + 1], XP)
                #     Wpq2 = SobolevGramMatrix(moments[t + 1, u + 1], moments[u + 1, t + 1], XP, XQ)
                #     #display(Wpq - Wpq2)
                # end 
                Wpq = SobolevGramMatrix(moments[t + 1, u + 1][1:N], moments[u + 1, t + 1][1:N], XP, XQ)
                #display(Wpq)
            end
            #the spaces P^{(i)} and D^iP^{(0)} are not the same 
            #these lines raise Wp from the former to the latter
            dq = zeros(T, n, n)

            for j in 1:u
                dq[j] = 0 
            end 

            for j in u+1:n 
                dq[j] = Dun[j - u, j]
            end   

            if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                for j in 1:n-t 
                    Wpq[j, :] = Wpq[j, :]*dp[t + j]
                end

                for j in 1:n-u 
                    Wpq[:, j] = Wpq[:, j]*dq[u + j]
                end 

                #display(Wpq)
                W[t+1:n, u+1:n] = W[t+1:n, u+1:n] + Wpq[1:n-t, 1:n-u]
                #display(W)
            end
        end 
    end

    return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
end


function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, ::Val{true}, ::Val{true}) 
    #println("Case 4")
    moments = computemoments2(T, fgS, n)

    @time W = SobolevGramMatrix(moments, fgS.S, n, Val(true), Val(true))

    return W
end
#can use a matrix of moments here because the inner product is diagonal
function SobolevGramMatrix(moments::Diagonal{Vector{T}, Vector{Vector{T}}}, S::ST, n::Int, ::Val{true}, ::Val{true}) where {T, ST <: Space}
    return SobolevGramMatrix(moments, S, n, true)
end
#===============================================================# 

function SobolevLaguerreGramMatrix(columns::Diagonal{Matrix{T}, Vector{Matrix{T}}}, n::Int, ::Val{true}, ::Val{true}) where {T, ST <: Space} 

end

function SobolevLaguerreGramMatrix(w::Matrix{T}, X::XT) where {T, XT <: AbstractMatrix{T}} 
    #w is the last two columns of the Gram matrix 
    @assert Base.size(X, 1) == Base.size(X, 2) == Base.size(w, 1) 
    @assert Base.size(w, 2) == 2
    n = Base.size(X, 1) 
    W = zeros(T, n, n) 
    W[:, n-1:n] = w 
    #X^⊤W - WX = 0 
    #X[i - 1, i]W[i - 1, j] + X[i, i]W[i, j] + X[i + 1, i]W[i + 1, j] = W[i, j - 1]X[j - 1, j] + W[i, j]X[j, j] + W[i, j + 1]X[j + 1, j] 
    #want to find W[i, j - 1] in terms of the other terms 
    #we have W[i, j - 1]X[j - 1, j] = X[i - 1, i]W[i - 1, j] + X[i, i]W[i, j] + X[i + 1, i]W[i + 1, j] - W[i, j]X[j, j] - W[i, j + 1]X[j + 1, j]
    for j in n-1:-1:2
        W[1, j - 1] = (X[1, 1]W[1, j] + X[2, 1]W[2, j] - W[1, j]X[j, j] - W[1, j + 1]X[j + 1, j])/X[j - 1, j]
        for i in 2:j-1 
            W[i, j - 1] = (X[i - 1, i]W[i - 1, j] + X[i, i]W[i, j] + X[i + 1, i]W[i + 1, j] - W[i, j]X[j, j] - W[i, j + 1]X[j + 1, j])/X[j - 1, j]
        end 
    end

    W = W + W' 

    for i in 1:n 
        W[i, i] = W[i, i]/2 
    end

    return W
end

function SobolevLaguerreGramMatrix(wp::Matrix{T}, wq::Matrix{T}, XP::XPT, XQ::XQT) where {T, XPT <: AbstractMatrix{T}, XQT <: AbstractMatrix{T}} 

end

#===============================================================#
#now we want to do the same for the banded transform

function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int; classical=false, diag=false, auto=true)
    N = 2*n - 1

    if classical || diag 
        auto = false 
    end 

    if auto 
        #automatically determine keyword values
        if isa(fgS.μ, Diagonal) 
            diag = true 
        else 
            diag = false 
        end

        if isclassical(fgS) 
            classical = true 
        else 
            classical = false 
        end
    end

    if classical 
        println("Classical")
    else 
        println("Not classical")
    end 

    if diag 
        println("Diagonal")
    else 
        println("Not diagonal")
    end

    return BandedSobolevGramMatrix(T, fgS, n, b, Val(classical), Val(diag))

    # if isa(fgS.μ, Diagonal)
    #     return BandedSobolevGramMatrix(T, fgS, n, b, true)
    # else
    #     w = bandedgramsubmatrix(fgS, 0, N - 1, 0, totalorder(fgS))
    #     #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1)

    #     X = Multiplication(Fun(x->x), fgS.S)[1:N, 1:N]

    #     W = BandedSobolevGramMatrix(w, X, b)
    #     return W
    # end
end

function BandedSobolevGramMatrix(moments::Matrix{Vector{T}}, S::ST, n::Int, b::Int; classical=false, diag=false, auto=true) where {T, ST <: Space}
    N = 2*n - 1
    #this keyword stuff works
    if classical || diag 
        auto = false 
    end 

    if auto 
        #automatically determine keyword values
        if isa(moments, Diagonal) 
            diag = true 
        else 
            diag = false 
        end

        if isclassical(S) 
            classical = true 
        else 
            classical = false 
        end
    end

    if classical 
        println("Classical")
    else 
        println("Not classical")
    end 

    if diag 
        println("Diagonal")
    else 
        println("Not diagonal")
    end

    return BandedSobolevGramMatrix(moments, S, n, b, Val(classical), Val(diag)) 
end

function BandedSobolevGramMatrix(moments::Matrix{T}, S::ST, n::Int, b::Int; classical=false, diag=false, auto=true) where {T, ST <: Space}
    N = 2*n - 1
    #this keyword stuff works
    if classical || diag 
        auto = false 
    end 

    if auto 
        #automatically determine keyword values
        diag = false

        if isclassical(S) 
            classical = true 
        else 
            classical = false 
        end
    end

    #@assert !classical

    if classical 
        println("Classical")
    else 
        println("Not classical")
    end 

    if diag 
        println("Diagonal")
    else 
        println("Not diagonal")
    end

    return BandedSobolevGramMatrix(moments, S, n, b, Val(classical), Val(diag)) 
end

function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, ::Val{false}, ::Val{false}) 
    println("Case 1")
    N = 2*n - 1
    w = bandedgramsubmatrix(fgS, 0, N - 1, 0, totalorder(fgS), b) 

    return BandedSobolevGramMatrix(w, fgS.S, n, b, Val(false), Val(false))
    #display(typeof(w))
    #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1)
    
end

function BandedSobolevGramMatrix(moments::Matrix{T}, S::ST, n::Int, b::Int, ::Val{false}, ::Val{false}) where {T, ST <: Space}
    N = 2*n - 1
    X = Multiplication(Fun(x->x), S)[1:N, 1:N]
    @time W = BandedSobolevGramMatrix(moments, X, b)

    return W
end

function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, ::Val{false}, ::Val{true}) 
    println("Case 2") 
    return BandedSobolevGramMatrix(T, fgS, n, b, Val(false), Val(false))
end

function BandedSobolevGramMatrix(moments::Matrix{T}, S::ST, n::Int, b::Int, ::Val{false}, ::Val{true}) where {T, ST <: Space} 
    return BandedSobolevGramMatrix(moments, S, n, Val(false), Val(false))
end

function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, ::Val{true}, ::Val{false}) 
    println("Case 3")
    #probably need a banded version of computemoments2() for this
    moments = bandedcomputemoments2(T, fgS, n, b) 
    S = fgS.S 

    @time W = BandedSobolevGramMatrix(moments, S, n, b, Val(true), Val(false))

    return W
end
#how do we make this banded?
function BandedSobolevGramMatrix(moments::Matrix{Vector{T}}, S::ST, n::Int, b::Int, ::Val{true}, ::Val{false}) where {T, ST <: Space}
    #the classical non-diagonal code goes here
    N = 2*n - 1

    s = totalorder(moments)

    #s = 2*Base.size(moments, 2) - 2

    W = BandedMatrix(Zeros(n, n), (b, b))
    Wpq = BandedMatrix(Zeros(n, n), (b, b)) 

    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    for t in 0:s 
        Dt = ApproxFun.Derivative(S, t)
        St = rangespace(Dt)
        Dtn = Dt[1:N, 1:N]

        XP = Multiplication(Fun(x->x), St)[1:N, 1:N]

        dp = zeros(T, n)

        for j in 1:t
            dp[j] = 0 
        end 

        for j in t+1:n 
            dp[j] = Dtn[j - t, j]
        end

        for u in 0:s-t
            @time Du = ApproxFun.Derivative(S, u) 
            Su = rangespace(Du)
            @time Dun = Du[1:N, 1:N]
            #maybe this one too?
            XQ = Multiplication(Fun(x->x), Su)[1:N, 1:N] 
            if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1)
                @time Wpq = BandedSobolevGramMatrix(moments[t + 1, u + 1], moments[u + 1, t + 1], XP, XQ, b)
                #println("Wpq:")
                #display(Wpq)
            end
            #the spaces P^{(i)} and D^iP^{(0)} are not the same 
            #these lines raise Wp from the former to the latter
            dq = zeros(T, n)

            for j in 1:u
                dq[j] = 0 
            end 

            for j in u+1:n 
                dq[j] = Dun[j - u, j]
            end   



            if Base.isassigned(moments, t + 1, u + 1) && Base.isstored(moments, t + 1, u + 1) 
                #display(dp)
                #display(dq)
                for j in 1:n-t 
                    for k in max(1, j - b):min(j + b, n)
                        Wpq[j, k] = Wpq[j, k]*dp[t + j]
                    end
                end

                for j in 1:n-u 
                    for i in max(1, j - b):min(j + b, n)
                        Wpq[i, j] = Wpq[i, j]*dq[u + j]
                    end
                end 
                #println("Wpq check")
                #display(Wpq)
                #probably only this line needs to be changed
                #but to what?
                #it is O(n^2) right now
                #if t > u, then from band(u - t) down, the bands are shorter
                # display(W[band(1)])
                # display(Wpq[band(1)])
                # display(Wpq)
                #surely there is a better way to do this
                for i in t+1:n 
                    for j in max(i - b, u + 1):min(i + b, n) 
                        W[i, j] = W[i, j] + Wpq[i - t, j - u]
                    end
                end

                # for i in max(t, u)+b+1:n 
                #     W[i, rowrange(W, i)] = W[i, rowrange(W, i)] + Wpq[i - t, rowrange(W, i) .- u]
                # end

                # for i in t+1:max(t, u)+b 
                #     for j in max(i - b, u + 1):min(i + b, n) 
                #         W[i, j] = W[i, j] + Wpq[i - t, j - u]
                #     end
                # end

                # if t > u 
                #     for k in u-t+1:b 
                #         W[band(k)][t+1:n-abs(k)] = W[band(k)][t+1:n-abs(k)] + Wpq[band(k - u + t)][1:n-t-abs(k)]
                #     end

                #     for k in -b:u-t 
                #         W[band(k)][u+1:n-abs(k)] = W[band(k)][u+1:n-abs(k)] + Wpq[band(k - u + t)][1:n-u-abs(k)]
                #     end
                #     #if u > t, then from band(t - u) up, the bands are shorter
                # elseif u > t 
                #     for k in -b:t-u-1
                #         W[band(k)][u+1:n-abs(k)] = W[band(k)][u+1:n-abs(k)] + Wpq[band(k - t + u)][1:n-u-abs(k)]
                #     end

                #     for k in t-u:b 
                #         W[band(k)][t+1:n-abs(k)] = W[band(k)][t+1:n-abs(k)] + Wpq[band(k - t + u)][1:n-t-abs(k)]
                #     end
                # else 
                #     for k in -b:b 
                #         W[band(k)][t+1:n-abs(k)] = W[band(k)][t+1:n-abs(k)] + Wpq[band(k)][1:n-t-abs(k)]
                #     end
                # end
                
                #@time W[t+1:n, u+1:n] = W[t+1:n, u+1:n] + Wpq[1:n-t, 1:n-u]
                #println("W check")
                #display(W)
            end
        end 
    end

    return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
end


function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, ::Val{true}, ::Val{true}) 
    println("Case 4")
    moments = bandedcomputemoments2(T, fgS, n, b)

    @time W = BandedSobolevGramMatrix(moments, fgS.S, n, b, Val(true), Val(true))

    return W
end
#can use a matrix of moments here because the inner product is diagonal
function BandedSobolevGramMatrix(moments::Diagonal{Vector{T}}, S::ST, n::Int, b::Int, ::Val{true}, ::Val{true}) where {T, ST <: Space}
    @time W = BandedSobolevGramMatrix(moments, S, n, b, true)
    return W
end
#===============================================================#
#s = 0 case of the more general constructor
function SobolevGramMatrix(w::Vector{T}, X::XT) where {T, XT <: AbstractMatrix{T}} 
    N = Base.size(w, 1)
    n = (N+1)÷2
    s = Base.size(w, 2) - 1
    @assert N == Base.size(X, 1) == Base.size(X, 2)
    @assert bandwidths(X) == (1, 1)
    W = zeros(T, N, N)

    for m in 1:N
        for n in 1:s+1
            W[m, 1] = w[m]
        end
    end

    for m in 2:N-1
        W[m, 2] = (X[m-1, m]*W[m-1, 1] + (X[m, m]-X[1, 1])*W[m, 1] + X[m+1, m]*W[m+1, 1])/X[2, 1]
    end
    for k in 3:n
        for m in k:N-k+1
            W[m, k] = (X[m-1, m]*W[m-1, k-1] + (X[m, m]-X[k-1, k-1])*W[m, k-1] + X[m+1, m]*W[m+1, k-1] - X[k-2, k-1]*W[m, k-2])/X[k, k-1]
        end
    end
    # last matrix is symmetric
    for k in 2:N
        for m in 1:k
            W[m, k] = W[k, m]
        end
    end

    return W[1:n, 1:n]
end
#generate a Sobolev-Gram matrix term satisfying XP^⊤W - WXQ = 0 where XP, XQ are both tridiagonal 
#we have XP^TW[i, j] = dot(XP^T[i, :], W[:, j]) = dot(XP[:, i], W[:, j]) = XP[i - 1, i]*W[i - 1, j] + XP[i, i]*W[i, j] + XP[i + 1, i]*W[i + 1, j]
#we have WXQ[i, j] = dot(W[i, :], XQ[:, j]) = W[i, j - 1]*XQ[j - 1, j] + W[i, j]*XQ[j, j] + W[i, j + 1]*XQ[j + 1, j]
#that is, XP[i - 1, i]*W[i - 1, j] + XP[i, i]*W[i, j] + XP[i + 1, i]*W[i + 1, j] - W[i, j - 1]*XQ[j - 1, j] - W[i, j]*XQ[j, j] - W[i, j + 1]*XQ[j + 1, j] = 0 
#we want to find W[i + 1, j] in terms of the other ones on the XQ side 
#W[i + 1, j] = (W[i, j - 1]*XQ[j - 1, j] + W[i, j]*XQ[j, j] + W[i, j + 1]*XQ[j + 1, j] - XP[i - 1, i]*W[i - 1, j] - XP[i, i]*W[i, j])/XP[i + 1, i]
#W[i, j + 1] = (XP[i - 1, i]*W[i - 1, j] + XP[i, i]*W[i, j] + XP[i + 1, i]*W[i + 1, j] - W[i, j - 1]*XQ[j - 1, j] - W[i, j]*XQ[j, j])/XQ[j + 1, j]
#on the XP side, we want to find W[i, j + 1] in terms of the other ones 

#in general we want to iterate the recurrence only up to the diagonal, so we want a row and column of W 
#can get these from moments of the bases P and Q
function SobolevGramMatrix(wp::Vector{T}, wq::Vector{T}, XP::XPT, XQ::XQT) where {T, XPT <: AbstractMatrix{T}, XQT <: AbstractMatrix{T}}
    @assert Base.length(wp) == Base.length(wq) 
    N = Base.length(wp)
    n = (N+1)÷2 

    @assert N == Base.size(XP, 1) == Base.size(XP, 2) == Base.size(XQ, 1) == Base.size(XQ, 2)
    @assert bandwidths(XP) == (1, 1)
    @assert bandwidths(XQ) == (1, 1)
    W = zeros(T, N, N) 

    for m in 1:N 
        W[m, 1] = wp[m] 
        W[1, m] = wq[m]
    end

    for m in 2:N-1 
        W[m, 2] = (XP[m - 1, m]*W[m - 1, 1] + XP[m, m]*W[m, 1] + XP[m + 1, m]*W[m + 1, 1] - W[m, 1]*XQ[1, 1])/XQ[2, 1]
    end

    for k in 3:n
        for m in k:N-k+1
            W[m, k] = (XP[m - 1, m]*W[m - 1, k - 1] + XP[m, m]*W[m, k - 1] + XP[m + 1, m]*W[m + 1, k - 1] - W[m, k - 2]*XQ[k - 2, k - 1] - W[m, k - 1]*XQ[k - 1, k - 1])/XQ[k, k - 1]
        end
    end 
    #... but maybe this isn't correct 
    for k in 2:N-1 
        W[2, k] = (W[1, k - 1]*XQ[k - 1, k] + W[1, k]*XQ[k, k] + W[1, k + 1]*XQ[k + 1, k] - XP[1, 1]*W[1, k])/XP[2, 1]
    end
    #something is wrong for k >= m
    #here we want to find W[i + 1, j] = (W[i, j - 1]*XQ[j - 1, j] + W[i, j]*XQ[j, j] + W[i, j + 1]*XQ[j, j + 1] - XP[i - 1, i]*W[i - 1, j] - XP[i, i]*W[i, j])/XP[i + 1, i]
    #... but this is correct? what?
    for m in 3:n 
        for k in m:N-m+1
            W[m, k] = (W[m - 1, k - 1]*XQ[k - 1, k] + W[m - 1, k]*XQ[k, k] + W[m - 1, k + 1]*XQ[k + 1, k] - XP[m - 2, m - 1]*W[m - 2, k] - XP[m - 1, m - 1]*W[m - 1, k])/XP[m, m - 1]
        end 
    end

    return W[1:n, 1:n]
end

function SobolevGramMatrix(w::AbstractMatrix{T}, X::XT) where {T, XT <: AbstractMatrix{T}}
    println("Dense start")
    N = Base.size(w, 1)
    n = (N+1)÷2
    s = Base.size(w, 2) - 1
    @assert N == Base.size(X, 1) == Base.size(X, 2)
    @assert bandwidths(X) == (1, 1)
    W = Vector{Matrix{T}}(undef, s+1)
    V = W[1] = zeros(T, N, N)
    #populate the (s + 1) given columns
    for m in 1:N
        for n in 1:s+1
            V[m, n] = w[m, n]
        end
    end
    for σ in 2:s+1
        # Populating initial conditions (columns) by definition through the matrix equation
        #W[σ] = XᵀW[σ-1]-W[σ-1]*X
        U = W[σ-1]
        V = W[σ] = zeros(T, N, N)
        V[1, 1] = X[1, 1]*U[1, 1] + X[2, 1]*U[2, 1] - U[1, 1]*X[1, 1] - U[1, 2]*X[2, 1]
        for m in 2:N-1
            V[m, 1] = X[m-1, m]*U[m-1, 1] + X[m, m]*U[m, 1] + X[m+1, m]*U[m+1, 1] - U[m, 1]*X[1, 1] - U[m, 2]*X[2, 1]
        end
        V[N, 1] = X[N-1, N]*U[N-1, 1] + X[N, N]*U[N, 1] - U[N, 1]*X[1, 1] - U[N, 2]*X[2, 1]

        for n in 2:s+2-σ
            V[1, n] = X[1, 1]*U[1, n] + X[2, 1]*U[2, n] - U[1, n-1]*X[n-1, n] - U[1, n]*X[n, n] - U[1, n+1]*X[n+1, n]
            for m in 2:N-1
                V[m, n] = X[m-1, m]*U[m-1, n] + X[m, m]*U[m, n] + X[m+1, m]*U[m+1, n] - U[m, n-1]*X[n-1, n] - U[m, n]*X[n, n] - U[m, n+1]*X[n+1, n]
            end
            V[N, n] = X[N-1, N]*U[N-1, n] + X[N, N]*U[N, n] - U[N, n-1]*X[n-1, n] - U[N, n]*X[n, n] - U[N, n+1]*X[n+1, n]
        end
        #println(σ)
        #display(W[σ])
    end

    # Populating subsequent columns of the last auxiliary matrix
    #println("V")
    V = W[s+1]
    for m in 2:N-1
        V[m, 2] = (X[m-1, m]*V[m-1, 1] + (X[m, m]-X[1, 1])*V[m, 1] + X[m+1, m]*V[m+1, 1])/X[2, 1]
    end
    for n in 3:n
        for m in n:N-n+1
            V[m, n] = (X[m-1, m]*V[m-1, n-1] + (X[m, m]-X[n-1, n-1])*V[m, n-1] + X[m+1, m]*V[m+1, n-1] - X[n-2, n-1]*V[m, n-2])/X[n, n-1]
        end
    end
    if iseven(s) # last matrix is symmetric
        for n in 2:N
            for m in 1:n
                V[m, n] = V[n, m]
            end
        end
    else # last matrix is skew-symmetric
        for n in 2:N
            for m in 1:n
                V[m, n] = -V[n, m]
            end
            V[n, n] = zero(T)
        end
    end
    #display(V)
    for σ in s:-1:1
        # Populating subsequent columns of the previous auxiliary matrix
        #W[σ] = XᵀW[σ-1]-W[σ-1]*X
        U = W[σ+1]
        V = W[σ]
        for n in (s+3-σ):n
            for m in n:N-n+1
                V[m, n] = (-U[m, n-1] + X[m-1, m]*V[m-1, n-1] + (X[m, m]-X[n-1, n-1])*V[m, n-1] + X[m+1, m]*V[m+1, n-1] - X[n-2, n-1]*V[m, n-2])/X[n, n-1]
            end
        end
        if iseven(σ) # matrix is skew-symmetric
            for n in 2:N
                for m in 1:n
                    V[m, n] = -V[n, m]
                end
                V[n, n] = zero(T)
            end
        else # matrix is symmetric
            for n in 2:N
                for m in 1:n
                    V[m, n] = V[n, m]
                end
            end
        end
        #println(σ)
        #display(W[σ])
    end

    #display(typeof(Symmetric(W[1][1:n, 1:n], :L)))
    #display(typeof(eval(XT.name.name)(view(X, 1:n, 1:n))))
    return SobolevGramMatrix(Symmetric(W[1][1:n, 1:n], :L), eval(XT.name.name)(view(X, 1:n, 1:n)), s)
end
#assume that we have s + 2 accurate final rows and columns of W_P^{(s)}
#how many final rows and columns do we need, exactly? 
#∇^{(s + 1)}(W_P^{(s)}) will be nonzero in the last s + 1 rows and columns 
#the value of that expression is then fully determined by the last 2s + 2 rows and columns of W_P^{(s)}
# function SobolevGramMatrix(w::AbstractMatrix{T}, X::XT) where {T, XT <: AbstractMatrix{T}}
#     N = Base.size(w, 1)
#     s = Base.size(w, 2) - 2
#     n = N - s - 1
#     @assert N == Base.size(X, 1) == Base.size(X, 2)
#     @assert bandwidths(X) == (1, 1)
#     W = Vector{Matrix{T}}(undef, s+1)
#     V = W[1] = zeros(T, N, N)
#     #populate the (s + 2) given columns
#     for m in 1:N
#         for n in 1:s+2
#             V[m, n] = w[m, n]
#         end
#     end
#     #first, get down to two accurate final rows and columns of W[σ]

# end
#s = 0 version of the below 
function BandedSobolevGramMatrix(w::Vector{T}, X::XT, b::Int) where {T, XT <: AbstractMatrix{T}} 
    N = Base.size(X, 1) 
    n = (N+1)÷2 

    @assert N == Base.size(X, 1) == Base.size(X, 2)
    @assert bandwidths(X) == (1, 1)
    W = BandedMatrix(Zeros(N, N), (b, b))
    #populate the (s + 1) given columns
    #display(w)
    #display(bandwidths(W))
    
    for i in 1:b+1
        W[i, 1] = w[i, 1]
    end

    #now X^⊤W - WX = 0
    #so we have that X[m - 1, m]W[m - 1, n] + X[m, m]W[m, n] + X[m + 1, m]W[m + 1, n] - W[m, n + 1]X[n + 1, n] - W[m, n]X[n, n] - W[m, n - 1]X[n - 1, n] = 0
    if b >= 1
        W[1, 2] = (X[1, 1]W[1, 1] + X[2, 1]W[2, 1] - W[1, 1]X[1, 1])/X[2, 1]
    end
    for i in max(2 - b, 2):min(2 + b, N - 1)
        W[i, 2] = (X[i - 1, i]W[i - 1, 1] + X[i, i]W[i, 1] + X[i + 1, i]W[i + 1, 1] - W[i, 1]X[1, 1])/X[2, 1]
    end  
    #we don't care about the (N, 2) entry
    for j in 2:n-1 
        if b >= j
            W[1, j + 1] = (X[1, 1]W[1, j] + X[2, 1]W[2, j] - W[1, j]X[j, j] - W[1, j - 1]X[j - 1, j])/X[j + 1, j]
        end
        for i in max(j - b + 1, 2):min(j + b + 1, N - 1) 
            W[i, j + 1] = (X[i - 1, i]W[i - 1, j] + X[i, i]W[i, j] + X[i + 1, i]W[i + 1, j] - W[i, j]X[j, j] - W[i, j - 1]X[j - 1, j])/X[j + 1, j]
        end 
    end

    return SobolevGramMatrix(Symmetric(W[1:n, 1:n], :L), eval(XT.name.name)(view(X, 1:n, 1:n)), 0, b)
end



#banded SobolevGramMatrix constructor
function BandedSobolevGramMatrix(w::AbstractMatrix{T}, X::XT, b::Int) where {T, XT <: AbstractMatrix{T}}
    #println("Banded start")
    N = Base.size(X, 1)
    n = (N+1)÷2
    s = Base.size(w, 2) - 1
    @assert N == Base.size(X, 1) == Base.size(X, 2)
    @assert bandwidths(X) == (1, 1)
    W = Vector{BandedMatrix{T}}(undef, s+1)
    V = W[1] = BandedMatrix(Zeros(N, N), (b, b))
    #populate the (s + 1) given columns
    display(w)
    for j in 1:s+1
        for i in max(j - b, 1):min(j + b, N)
            V[i, j] = w[i, j]
        end
    end

    #println("b =")
    #println(b)
    #display(V)

    for σ in 2:s+1
        # Populating initial conditions (columns) by definition through the matrix equation
        #W[σ] = XᵀW[σ-1]-W[σ-1]*X
        U = W[σ-1]
        V = W[σ] = BandedMatrix(Zeros(N, N), (b + σ - 1, b + σ - 1))
        b1 = b + σ - 1

        #start from here tomorrow
        #this can go unaltered as long as W is at least tridiagonal 
        #split the diagonal case off into a special case?
        V[1, 1] = X[1, 1]*U[1, 1] + X[2, 1]*U[2, 1] - U[1, 1]*X[1, 1] - U[1, 2]*X[2, 1]
        #for banded entries in first column 
        #but this is only if they exist - need to split this off for boundary bands
        for i in 2:b1-1
            V[i, 1] = X[i-1, i]*U[i-1, 1] + X[i, i]*U[i, 1] + X[i+1, i]*U[i+1, 1] - U[i, 1]*X[1, 1] - U[i, 2]*X[2, 1]
        end
        V[b1, 1] = X[b1-1, b1]*U[b1-1, 1] + X[b1, b1]*U[b1, 1] - U[b1, 1]*X[1, 1] - U[b1, 2]*X[2, 1]
        V[b1+1, 1] = X[b1, b1+1]*U[b1, 1] - U[b1+1, 2]*X[2, 1]
        #subsequent columns where the (1, j) entry is still nonzero
        for j in 2:min(b1+1, s+2-σ)
            #println(j)
            #println(b1)
            V[1, j] = X[1, 1]*U[1, j] + X[2, 1]*U[2, j] - U[1, j-1]*X[j-1,j] - U[1, j]*X[j, j] - U[1, j+1]*X[j+1, j]
            for i in 2:b1+j-2
                V[i, j] = X[i-1, i]*U[i-1, j] + X[i, i]*U[i, j] + X[i+1, i]*U[i+1, j] - U[i, j-1]*X[j-1, j] - U[i, j]*X[j, j] - U[i, j+1]*X[j+1, j]
            end
            V[b1+j-1, j] = X[b1+j-2, b1+j-1]*U[b1+j-2, j] + X[b1+j-1, b1+j-1]*U[b1+j-1, j] - U[b1+j-1, j]*X[j, j] - U[b1+j-1, j+1]*X[j+1, j]
            V[b1+j, j] = X[b1+j-1, b1+j]*U[b1+j-1, j] - U[b1+j, j+1]*X[j+1, j]
            
        end
        #subsequent columns where the (1, j) entry is zero
        for j in b1+2:s+2-σ
            V[j-b1, j] = X[j-b1+1, j-b1]*U[j-b1+1, j] - U[j-b1, j-1]*X[j-1, j]
            V[j-b1+1, j] = X[j-b1+1, j-b1+1]*U[j-b1+1, j] + X[j-b1+1+1, j-b1+1]*U[j-b1+1+1, j] - U[j-b1+1, j-1]*X[j-1, j] - U[j-b1+1, j]*X[j, j]
            for i in j-b1+2:j+b1-2
                V[i, j] = X[i-1, i]*U[i-1, j] + X[i, i]*U[i, j] + X[i+1, i]*U[i+1, j] - U[i, j-1]*X[j-1, j] - U[i, j]*X[j, j] - U[i, j+1]*X[j+1, j]
            end
            V[b1+j-1, j] = X[b1+j-2, b1+j-1]*U[b1+j-2, j] + X[b1+j-1, b1+j-1]*U[b1+j-1, j] - U[b1+j-1, j]*X[j, j] - U[b1+j-1, j+1]*X[j+1, j]
            V[b1+j, j] = X[b1+j-1, b1+j]*U[b1+j-1, j] - U[b1+j, j+1]*X[j+1, j]
        end
        #println(σ)
        #display(W[σ])
    end
    # Populating subsequent columns of the last auxiliary matrix (bandwidth b+s)
    #println("V")
    V = W[s+1]
    for i in 2:b+s
        V[i, 2] = (X[i-1, i]*V[i-1, 1] + (X[i, i]-X[1, 1])*V[i, 1] + X[i+1, i]*V[i+1, 1])/X[2, 1]
    end
    V[b+s+1, 2] = (X[b+s, b+s+1]*V[b+s, 1] + (X[b+s+1, b+s+1]-X[1, 1])*V[b+s+1, 1])/X[2, 1]
    V[b+s+2, 2] = (X[b+s+1, b+s+2]*V[b+s+1, 1])/X[2, 1]
    for j in 3:n
        for i in j:j+b+s
            V[i, j] = (X[i-1, i]*V[i-1, j-1] + (X[i, i]-X[j-1, j-1])*V[i, j-1] + X[i+1, i]*V[i+1, j-1] - X[j-2, j-1]*V[i, j-2])/X[j, j-1]
        end
        V[j+b+s-1, j] = (X[j+b+s-2, j+b+s-1]*V[j+b+s-2, j-1] + (X[j+b+s-1, j+b+s-1]-X[j-1, j-1])*V[j+b+s-1, j-1])/X[j, j-1]
        V[j+b+s, j] = (X[j+b+s-1, j+b+s]*V[j+b+s-1, j-1])/X[j, j-1]
    end
    if iseven(s) # last matrix is symmetric
        for j in 2:N
            for i in max(j-b-s, 1):j
                V[i, j] = V[j, i]
            end
        end
    else # last matrix is skew-symmetric
        for j in 2:N
            for i in max(j-b-s, 1):j
                V[i, j] = -V[j, i]
            end
            V[j, j] = zero(T)
        end
    end
    #display(V)
    #display(X)
    #correct up until here
    #but only for the principal finite section
    #this process introduces some fictional entries just outside of it near the centre of the matrix, but we should never use those
    for σ in s:-1:1
        # Populating subsequent columns of the previous auxiliary matrix
        #W[σ] = XᵀW[σ-1]-W[σ-1]*X
        U = W[σ+1]
        V = W[σ]
        #bandwidth of the matrix
        #U has bandwidth b + σ = b1 + 1
        #V has bandwidth b1
        b1 = b + σ - 1
        #println(b1)
        for j in (s+3-σ):n
            #println(j)
            for i in j:j+b1
                V[i, j] = (-U[i, j-1] + X[i-1, i]*V[i-1, j-1] + (X[i, i]-X[j-1, j-1])*V[i, j-1] + X[i+1, i]*V[i+1, j-1] - X[j-2, j-1]*V[i, j-2])/X[j, j-1]
                #display(V[i, j])
            end
            V[j+b1-1, j] = (-U[j+b1-1, j-1] + X[j+b1-2, j+b1-1]*V[j+b1-2, j-1] + (X[j+b1-1, j+b1-1]-X[j-1, j-1])*V[j+b1-1, j-1])/X[j, j-1]
            V[j+b1, j] = (-U[j+b1, j-1] + X[j+b1-1, j+b1]*V[j+b1-1, j-1])/X[j, j-1]
            #display(V[:, j])
        end  
        # if iseven(σ) # matrix is skew-symmetric
        #     for j in 2:N
        #         for i in 1:n
        #             V[i, j] = -V[j, i]
        #         end
        #         V[j, j] = zero(T)
        #     end
        # else # matrix is symmetric
        #     for j in 2:N
        #         for i in 1:n
        #             V[i, j] = V[j, i]
        #         end
        #     end
        # end
        #println(σ)
        #display(W[σ])
        #display(V)
        W[σ] = V
    end

    return SobolevGramMatrix(Symmetric(W[1][1:n, 1:n], :L), eval(XT.name.name)(view(X, 1:n, 1:n)), s, b)
end
#W has bandwidth b
#we have restricted the range of these for loops now but the edge cases still probably don't work 
#(do they call on entries that are zero? that's fine, so what exactly is the problem here? need to test this some more)
function BandedSobolevGramMatrix(wp::Vector{T}, wq::Vector{T}, XP::XPT, XQ::XQT, b::Int) where {T, XPT <: AbstractMatrix{T}, XQT <: AbstractMatrix{T}}
    @assert Base.length(wp) == Base.length(wq) 
    #N = Base.length(wp)
    N = Base.size(XP, 1)
    n = (N+1)÷2

    @assert N == Base.size(XP, 1) == Base.size(XP, 2) == Base.size(XQ, 1) == Base.size(XQ, 2)
    @assert bandwidths(XP) == (1, 1)
    @assert bandwidths(XQ) == (1, 1)
    W = BandedMatrix(Zeros(N, N), (b, b)) 

    for m in 1:min(b+1, N)
        W[m, 1] = wp[m] 
        W[1, m] = wq[m]
    end

    for m in 2:min(b + 2, N-1) 
        W[m, 2] = (XP[m - 1, m]*W[m - 1, 1] + XP[m, m]*W[m, 1] + XP[m + 1, m]*W[m + 1, 1] - W[m, 1]*XQ[1, 1])/XQ[2, 1]
    end

    for k in 3:n
        for m in k:min(N-k+1, k + b)
            W[m, k] = (XP[m - 1, m]*W[m - 1, k - 1] + XP[m, m]*W[m, k - 1] + XP[m + 1, m]*W[m + 1, k - 1] - W[m, k - 2]*XQ[k - 2, k - 1] - W[m, k - 1]*XQ[k - 1, k - 1])/XQ[k, k - 1]
        end
    end 
    #... but maybe this isn't correct 
    for k in 2:min(b+2, N-1) 
        W[2, k] = (W[1, k - 1]*XQ[k - 1, k] + W[1, k]*XQ[k, k] + W[1, k + 1]*XQ[k + 1, k] - XP[1, 1]*W[1, k])/XP[2, 1]
    end
    #something is wrong for k >= m
    #here we want to find W[i + 1, j] = (W[i, j - 1]*XQ[j - 1, j] + W[i, j]*XQ[j, j] + W[i, j + 1]*XQ[j, j + 1] - XP[i - 1, i]*W[i - 1, j] - XP[i, i]*W[i, j])/XP[i + 1, i]
    #... but this is correct? what?
    for m in 3:n 
        for k in m:min(N-m+1, m + b)
            W[m, k] = (W[m - 1, k - 1]*XQ[k - 1, k] + W[m - 1, k]*XQ[k, k] + W[m - 1, k + 1]*XQ[k + 1, k] - XP[m - 2, m - 1]*W[m - 2, k] - XP[m - 1, m - 1]*W[m - 1, k])/XP[m, m - 1]
        end 
    end
    
    return W[1:n, 1:n]
end
#stable recurrence for classical polynomials and diagonal inner products 
#only implemented for Jacobi polynomials currently
#need to work on this - this is almost fixed but there is something somehow wrong with either the vector d or the mass matrices Wp
# function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, diag::Bool)
#     μ = fgS.μ 
#     S = fgS.S 
#     display(S)
#     SS = S 

#     N = 2*n - 1

#     @assert Base.size(μ, 1) == Base.size(μ, 2)
#     @assert isa(μ, Diagonal) 

#     s = totalorder(fgS)

#     W = zeros(T, n, n)
#     Wp = zeros(T, n, n) 
#     w = zeros(T, N)

#     X = Multiplication(Fun(x->x), S)[1:N, 1:N]

#     #needs a bit of work - we need the ClassicalOrthogonalPolynomials derivative operator, if it is still available here
#     d2 = ones(T, n) 

#     for i in 0:div(s, 2) 
#         Di = ApproxFun.Derivative(S, i)
#         Si = rangespace(Di)
#         @time Din = Di[1:N, 1:N]
#         #display(Din)
        
#         q = j->Fun(Si, [zeros(j); 1.0])
#         println("Check")
#         @time w = threshold!([sum(q(j)*μ[i+1, i+1].μ) for j in 0:N-1], 100eps())

#         XP = Multiplication(Fun(x->x), Si)[1:N, 1:N]
            
#         Wp = SobolevGramMatrix(w, XP)

#         #display(Wp)

#         d = zeros(T, n)
#         #d2 = ones(T, n)

#         for j in 1:i
#             d[j] = 0 
#         end 

#         for j in i+1:n 
#             d[j] = Din[j - i, j]
#         end

#         for j in 1:n-i 
#             Wp[j, :] = Wp[j, :]*d[i + j]
#         end

#         for j in 1:n-i 
#             Wp[:, j] = Wp[:, j]*d[i + j]
#         end 

#         @time W[i+1:n, i+1:n] = W[i+1:n, i+1:n] + Wp[1:n-i, 1:n-i]
#         #@time Wn = view(Diagonal(d), i+1:n, i+1:n)*view(Wp, 1:n-i, 1:n-i)*view(Diagonal(d), i+1:n, i+1:n) 
#         #display(Wn)
#         #@time W[i+1:n, i+1:n] = view(W, i+1:n, i+1:n) + Wn
#         #display(W)
#     end

#     return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
# end

function SobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, diag::Bool)
    moments = computemoments2(T, fgS, n)
    S = fgS.S 

    @time W = SobolevGramMatrix(moments, S, n, diag)
    
    return W
end
#this corresponds to the wrong case
function SobolevGramMatrix(moments::Diagonal{Vector{T}}, S::ST, n::Int, diag::Bool) where {T, ST <: Space} 
    N = 2*n - 1

    s = 2*Base.size(moments, 2) - 2

    W = zeros(T, n, n)
    Wp = zeros(T, n, n) 
    w = zeros(T, N)

    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    #needs a bit of work - we need the ClassicalOrthogonalPolynomials derivative operator, if it is still available here
    #d2 = ones(T, n) 

    for i in 0:div(s, 2) 
        Di = ApproxFun.Derivative(S, i)
        Si = rangespace(Di)
        Din = Di[1:N, 1:N]

        XP = Multiplication(Fun(x->x), Si)[1:N, 1:N] 
        Wp = SobolevGramMatrix(moments[i + 1, i + 1], XP)
        d = zeros(T, n)

        for j in 1:i
            d[j] = 0 
        end 

        for j in i+1:n 
            d[j] = Din[j - i, j]
        end

        for j in 1:n-i 
            Wp[j, :] = Wp[j, :]*d[i + j]
        end

        for j in 1:n-i 
            Wp[:, j] = Wp[:, j]*d[i + j]
        end 

        W[i+1:n, i+1:n] = W[i+1:n, i+1:n] + Wp[1:n-i, 1:n-i]
    end

    return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
end


#now runs in the correct time complexity
function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, diag::Bool)
    μ = fgS.μ 
    S = fgS.S 
    SS = S 

    N = 2*n - 1

    @assert Base.size(μ, 1) == Base.size(μ, 2)
    @assert isa(μ, Diagonal)

    s = totalorder(fgS)

    W = BandedMatrix(Zeros(n, n), (b, b))
    Wp = BandedMatrix(Zeros(n, n), (b, b)) 
    w = zeros(T, N)

    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    #needs a bit of work - we need the ClassicalOrthogonalPolynomials derivative operator, if it is still available here
    d2 = ones(T, n) 

    for i in 0:div(s, 2) 
        #println(i)
        Di = ApproxFun.Derivative(S, i)
        Si = rangespace(Di)
        Din = Di[1:N, 1:N]
        #display(Din)
        
        q = j->Fun(Si, [zeros(j); 1.0])
        w = threshold!([sum(q(j)*μ[i+1, i+1].μ) for j in 0:b], 100eps())
        XP = Multiplication(Fun(x->x), Si)[1:N-2*i, 1:N-2*i]
        Wp = BandedSobolevGramMatrix(w, XP, b)
        #display(Wp)

        d = zeros(T, n - i)
        #d2 = ones(T, n)
        d = Din[band(i)][1:n-i]

        # for j in 1:i
        #     d2[j] = 0 
        # end 

        # for j in i+1:n 
        #     d2[j] = Din[j - i, j]
        # end

        # @test d ≈ d2
        #println("Checking types")
        #display(Wp.W)
        #the rest works flawlessly but these two lines are too slow
        Wpp = BandedMatrix(Wp.W, (b, b))
        Wn = BandedMatrix(Diagonal(d), (0, 0))*Wpp*BandedMatrix(Diagonal(d), (0, 0))
        #display(typeof(Wn))
        #display(typeof(W))
        # for k in -b:b 
        #     W[band(k)][i+1:n-abs(k)] = W[band(k)][i+1:n-abs(k)] + Wn[band(k)]
        # end
        #this addition has been fixed to be O(bn)
        #W2 = W 
        W.data[:, i+1:n] = W.data[:, i+1:n] + Wn.data
        #@time W2[i+1:n, i+1:n] = W2[i+1:n, i+1:n] + Wn

        #display(W - W2)
        #display(norm(W - W2)/norm(W2))
        #display(W)
    end

    return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
end

# function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, diag::Bool) 
#     moments = computemoments2(T, fgS, b+1)
#     S = fgS.S

#     return BandedSobolevGramMatrix(moments, S, n, b, diag)
# end

function BandedSobolevGramMatrix(moments::Diagonal{Vector{T}}, S::ST, n::Int, b::Int, diag::Bool) where {T, ST <: Space}

    N = 2*n - 1

    s = 2*Base.size(moments, 2) - 2

    W = BandedMatrix(Zeros(n, n), (b, b))
    Wp = BandedMatrix(Zeros(n, n), (b, b)) 

    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    #needs a bit of work - we need the ClassicalOrthogonalPolynomials derivative operator, if it is still available here
    d2 = ones(T, n) 

    for i in 0:div(s, 2) 
        #println(i)
        Di = ApproxFun.Derivative(S, i)
        Si = rangespace(Di)
        Din = Di[1:N, 1:N]
        #display(Din)
        
        XP = Multiplication(Fun(x->x), Si)[1:N-2*i, 1:N-2*i]
        Wp = BandedSobolevGramMatrix(moments[i + 1, i+1], XP, b)
        #display(Wp.W)
        #display(Wp)

        d = zeros(T, n - i)
        #d2 = ones(T, n)
        @time d = Din[band(i)][1:n-i]

        # for j in 1:i
        #     d2[j] = 0 
        # end 

        # for j in i+1:n 
        #     d2[j] = Din[j - i, j]
        # end

        # @test d ≈ d2
        #println("Checking types")
        #display(Wp.W)
        #the rest works flawlessly but these two lines are too slow
        Wpp = BandedMatrix(Wp.W, (b, b))
        #display(Wpp)
        Wn = BandedMatrix(Diagonal(d), (0, 0))*Wpp*BandedMatrix(Diagonal(d), (0, 0))

        #display(Wpp.data)
        #display(Wn.data)

        # for j in 1:n-i 
        #     for k in max(j-b, 1):min(j+b, n-i) 
        #         Wpp[j, k] = d[j]*Wpp[j, k]
        #     end
        # end

        # for j in 1:n-i 
        #     for k in max(j-b, 1):min(j+b, n-i) 
        #         Wpp[k, j] = d[j]*Wpp[k, j]
        #     end
        # end

        #display(Wpp.data)
        #display(Wn)
        #display(typeof(Wn))
        #display(typeof(W))
        # for k in -b:b 
        #     W[band(k)][i+1:n-abs(k)] = W[band(k)][i+1:n-abs(k)] + Wn[band(k)]
        # end
        #this addition has been fixed to be O(bn)
        #W2 = W 
        W.data[:, i+1:n] = W.data[:, i+1:n] + Wn.data
        #@time W2[i+1:n, i+1:n] = W2[i+1:n, i+1:n] + Wn

        #display(W - W2)
        #display(norm(W - W2)/norm(W2))
        #display(W)
    end

    return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
end

# function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int, diag::Bool)
#     μ = fgS.μ 
#     S = fgS.S 
#     SS = S 

#     N = 2*n - 1

#     @assert Base.size(μ, 1) == Base.size(μ, 2)
#     @assert isa(μ, Diagonal) 
#     @assert isa(S, Jacobi)

#     bS = maximum(b)

#     s = 2*Base.size(μ, 1) - 2

#     W = BandedMatrix(Zeros(n, n), (b, b))
#     Wp = BandedMatrix(Zeros(n, n), (b, b)) 
#     d = ones(T, n)

#     X = Multiplication(Fun(x->x), S)[1:N, 1:N]

#     p = j->Fun(S, [zeros(j); 1.0])

#     for i in 0:div(s, 2)
#         println(i)
#         p = j->Fun(SS, [zeros(j); 1.0])
#         XP = Multiplication(Fun(x->x), SS)[1:N, 1:N]
#         w = threshold!([sum(p(j)*μ[i+1, i+1].μ) for j in 0:b], 100eps()) 
#         #display(typeof(w))

#         Wp = BandedSobolevGramMatrix(w, XP, b)
#         #display(typeof(Wp))
#         #println(i)
#         #display(Wp)
#         #println("Allocation check:")
#         #display(typeof(view(Wp.W, 1:n-i, 1:n-i)))
#         @time Wb = BandedMatrix(Wp.W, (b, b))
#         display(Base.size(Wb))

#         # for j in 1:n 
#         #     for k in max(1, j - b[i + 1]):min(n, j + b[i + 1]) 
#         #         Wb[j, k] = d[j]*Wb[j, k]*d[k]
#         #     end
#         # end
#         @time Wn = Diagonal(view(d, i+1:n))*Wp.W[1:n-i, 1:n-i]*Diagonal(view(d, i+1:n)) 
#         #display(typeof(Wn))
#         #display(typeof(view(W, i+1:n, i+1:n)))
#         #display(Wn)
#         #Wn = view(Diagonal(d), i+1:n, i+1:n)*view(Wp, 1:n-i, 1:n-i)*view(Diagonal(d), i+1:n, i+1:n) 
#         #display(Wn)
#         #display(typeof(W))
#         #display(typeof(Wb))
#         @time W[i+1:n, i+1:n] = W[i+1:n, i+1:n] + Wn

#         #W.data[1:b+1, i+b+1:n] = W.data[1:b+1, i+b+1:n] + Wb.data[1:b+1, 1:n-i]
#         #display(W)

#         for j in 1:i 
#             d[j] = 0 
#         end 
#         for j in i+1:n 
#             d[j] = ((j + SS.a + SS.b - i)/2)*d[j]
#         end

#         SS = Jacobi(SS.b + 1, SS.a + 1)
#     end

#     return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
# end

# function BandedSobolevGramMatrix(T::Type, fgS::SobolevInnerProduct, n::Int, b::Vector{Int}, diag::Bool)
#     μ = fgS.μ 
#     S = fgS.S 
#     SS = S 

#     N = 2*n - 1

#     @assert Base.size(μ, 1) == Base.size(μ, 2)
#     @assert isa(μ, Diagonal) 
#     @assert isa(S, Jacobi)

#     bS = maximum(b)

#     s = 2*Base.size(μ, 1) - 2

#     W = BandedMatrix(Zeros(n, n), (bS, bS))
#     Wp = BandedMatrix(Zeros(n, n), (b[1], b[1])) 
#     d = ones(T, n)

#     @time X = Multiplication(Fun(x->x), S)[1:N, 1:N]

#     p = j->Fun(S, [zeros(j); 1.0])

#     for i in 0:div(s, 2)
#         println(i)
#         p = j->Fun(SS, [zeros(j); 1.0])
#         @time XP = Multiplication(Fun(x->x), SS)[1:N, 1:N]
#         w = threshold!([sum(p(j)*μ[i+1, i+1]) for j in 0:b[i + 1]], 100eps()) 
#         #display(typeof(w))

#         Wp = BandedSobolevGramMatrix(w, XP, b[i + 1])
#         #display(typeof(Wp))
#         #println(i)
#         #display(Wp)
#         #println("Allocation check:")
#         #display(typeof(view(Wp.W, 1:n-i, 1:n-i)))
#         @time Wb = BandedMatrix(Wp.W, (b[i + 1], b[i + 1]))
#         display(Base.size(Wb))
#         display(Wb)

#         # for j in 1:n 
#         #     for k in max(1, j - b[i + 1]):min(n, j + b[i + 1]) 
#         #         Wb[j, k] = d[j]*Wb[j, k]*d[k]
#         #     end
#         # end
#         @time Wn = Diagonal(view(d, i+1:n))*Wp.W[1:n-i, 1:n-i]*Diagonal(view(d, i+1:n)) 
#         #display(typeof(Wn))
#         #display(typeof(view(W, i+1:n, i+1:n)))
#         #display(Wn)
#         #Wn = view(Diagonal(d), i+1:n, i+1:n)*view(Wp, 1:n-i, 1:n-i)*view(Diagonal(d), i+1:n, i+1:n) 
#         #display(Wn)
#         #display(typeof(W))
#         #display(typeof(Wb))
#         @time W[i+1:n, i+1:n] = W[i+1:n, i+1:n] + Wn

#         #W.data[1:b+1, i+b+1:n] = W.data[1:b+1, i+b+1:n] + Wb.data[1:b+1, 1:n-i]
#         #display(W)

#         for j in 1:i 
#             d[j] = 0 
#         end 
#         for j in i+1:n 
#             d[j] = ((j + SS.a + SS.b - i)/2)*d[j]
#         end

#         SS = Jacobi(SS.b + 1, SS.a + 1)
#     end

#     return SobolevGramMatrix(Symmetric(W), X[1:n, 1:n], s)
# end


#sum(binomial(s+1, i)*(X^(s+1-i))'*W*(-X)^i for i in 0:s+1) ≈ G*[zeros(s+1, s+1) I; -I zeros(s+1, s+1)]*G'
#This returns G, respecting the skew-symmetry of the right-hand side.

function compute_skew_generators(W::SobolevGramMatrix{T, s}) where {T, s}
    X = W.X
    n = size(W, 1)
    G = zeros(T, n, 2s+2)
    gjm1 = view(G, :, 2:2s+2)
    gjm1 .= W*X[:, n-2s:n] - X'W[:, n-2s:n]
    for j in 2:s+1
        gj = view(G, :, j+1:2s+2)
        gj .= gjm1*X[n-2s-2+j:n, n-2s-1+j:n] - X'view(gjm1, :, 2:2s+3-j)
        gjm1 = gj
    end
    for j in 1:s+1
        for i in 1:n
            G[i, j] = zero(T)
        end
        G[n-s-1+j, j] = one(T)
    end
    for j in 1:s+1
        for i in n-s-1+j:n
            G[i, j+s+1] = zero(T)
        end
    end
    return G
end

function cholesky(W::SobolevGramMatrix{T}) where T
    cholesky(MemoryLayout(W), W)
end

function cholesky(_, W::SobolevGramMatrix{T, 2}) where T
    n = size(W, 1)
    F1 = zeros(T, n, 6)
    F2 = zeros(T, n, 6)
    M1 = zeros(T, 6, 6)
    M2 = zeros(T, 6, 6)
    F̂1 = zeros(T, n, 8)
    F̂2 = zeros(T, n, 8)
    M̂1 = zeros(T, 8, 8)
    M̂2 = zeros(T, 8, 8)
    G = compute_skew_generators(W)
    J = [zeros(T, 3, 3) I; -I zeros(T, 3, 3)]
    L = zeros(T, n, n)
    X = W.X
    c = W[:, 1]
    ĉ = zeros(T, n)
    c1 = X'W[:, 1]-W[:, 1:2]*X[1:2, 1]
    ĉ1 = zeros(T, n)
    w1 = X'W[:, 1:2]-W[:, 1:3]*X[1:3, 1:2]
    c2 = X'w1[:, 1]-w1[:, 1:2]*X[1:2, 1]
    ĉ2 = zeros(T, n)
    l = zeros(T, n)
    v = zeros(T, n)
    x1 = zeros(T, n)
    row1 = zeros(T, n)
    w1 = zeros(T, n)
    w2 = zeros(T, n)
    fastcholesky!(L, W.X, F1, F2, M1, M2, F̂1, F̂2, M̂1, M̂2, G, J, c, ĉ, c1, ĉ1, c2, ĉ2, l, v, x1, row1, w1, w2, n)
    return Cholesky(L, 'L', 0)
end

function fastcholesky!(L::Matrix{T}, X, F1, F2, M1, M2, F̂1, F̂2, M̂1, M̂2, G, J, c, ĉ, c1, ĉ1, c2, ĉ2, l, v, x1, row1, w1, w2, n) where T
    @inbounds @simd for k in 1:n-1
        d = sqrt(c[k])
        for j in k:n
            L[j, k] = l[j] = c[j]/d
        end
        v = G*J*G[k, :] + F2*M2*F2[k, :]
        #for j in k:n
        #    v[j] = G[j, 1]*G[k, 2] - G[j, 2]*G[k, 1]
        #end
        for j in k+1:n-1
            ĉ2[j] = (X[j-1, j]*c2[j-1] + (X[j, j]-X[k, k])*c2[j] + X[j+1, j]*c2[j+1] + c2[k]*row1[j] - row1[k]*c2[j] - v[j])/X[k+1, k]
        end
        ĉ2[n] = (X[n-1, n]*c2[n-1] + (X[n, n]-X[k, k])*c2[n] + c2[k]*row1[n] - row1[k]*c2[n] - v[n])/X[k+1, k]
        v = F1*M1*F1[k, :]
        ĉ1[k] = -c1[k+1] # skew-symmetry
        for j in k+1:n-1
            ĉ1[j] = (X[j-1, j]*c1[j-1] + (X[j, j]-X[k, k])*c1[j] + X[j+1, j]*c1[j+1] + c1[k]*row1[j] - row1[k]*c1[j] - v[j] - c2[j])/X[k+1, k]
        end
        ĉ1[n] = (X[n-1, n]*c1[n-1] + (X[n, n]-X[k, k])*c1[n] + c1[k]*row1[n] - row1[k]*c1[n] - v[n] - c2[n])/X[k+1, k]
        ĉ2[k] = c2[k+1] # symmetry
        for j in k+1:n-1
            ĉ[j] = (X[j-1, j]*c[j-1] + (X[j, j]-X[k, k])*c[j] + X[j+1, j]*c[j+1] + c[k]*row1[j] - row1[k]*c[j] - c1[j])/X[k+1, k]
        end
        ĉ[n] = (X[n-1, n]*c[n-1] + (X[n, n]-X[k, k])*c[n] + c[k]*row1[n] - row1[k]*c[n] - c1[n])/X[k+1, k]

        cst = c1[k]/d
        for j in k+1:n
            w1[j] = (c1[j] - cst*l[j])/d
        end
        cst = c2[k]/d
        for j in k+1:n
            w2[j] = (c2[j] - cst*l[j])/d
        end

        x1[k] = X[k, k]*l[k] + X[k+1, k]*l[k+1]
        for j in k+1:n-1
            x1[j] = X[j-1, j]*l[j-1] + X[j, j]*l[j] + X[j+1, j]*l[j+1]
        end
        x1[n] = X[n-1, n]*l[n-1] + X[n, n]*l[n]
        for j in k:n
            x1[j] += d*row1[j]
        end
        cst = x1[k]/d
        for j in k+1:n
            x1[j] -= cst*l[j]
        end

        # The symmetric rank-2 update to F1: (w1*x1' + x1*w1')_{k+1:n, k+1:n}
        # The skew-symmetric rank-2 update to F2: (w2*x1' - x1*w2')_{k+1:n, k+1:n}


        cst = X[k+1, k]/d
        for j in k+1:n
            row1[j] = -cst*l[j]
        end
        cst = c[k+1]/d
        for j in k:n
            c[j] = ĉ[j] - cst*l[j]
        end

        cst = l[k+1]/d
        for j in k:n
            ĉ1[j] = ĉ1[j] - cst*c1[j]
            ĉ2[j] = ĉ2[j] - cst*c2[j]
        end
        cst1 = c1[k] = ĉ1[k]/d
        cst2 = c2[k] = ĉ2[k]/d
        for j in k+1:n
            c1[j] = ĉ1[j] - cst1*l[j]
            c2[j] = ĉ2[j] - cst2*l[j]
        end

        for i in 1:6
            fd = F1[k, i]/d
            for j in k:n
                F1[j, i] -= l[j]*fd
            end
            for j in 1:k
                F1[j, i] = 0
            end
        end
        view(F̂1, k+1:n, 1:6) .= view(F1, k+1:n, 1:6)
        view(F̂1, k+1:n, 7) .= view(x1, k+1:n)
        view(F̂1, k+1:n, 8) .= view(w1, k+1:n)
        view(M̂1, 1:6, 1:6) .= M1
        view(M̂1, 1:6, 7:8) .= zero(T)
        view(M̂1, 7:8, 1:6) .= zero(T)
        M̂1[7, 7] = M̂1[8, 8] = zero(T)
        M̂1[7, 8] = M̂1[8, 7] = one(T)
        conserve_rank!(F1, M1, F̂1, M̂1, n, k, 6)

        for i in 1:6
            fd = F2[k, i]/d
            for j in k:n
                F2[j, i] -= l[j]*fd
            end
            for j in 1:k
                F2[j, i] = 0
            end
        end
        view(F̂2, k+1:n, 1:6) .= view(F2, k+1:n, 1:6)
        view(F̂2, k+1:n, 7) .= view(x1, k+1:n)
        view(F̂2, k+1:n, 8) .= view(w2, k+1:n)
        view(M̂2, 1:6, 1:6) .= M2
        view(M̂2, 1:6, 7:8) .= zero(T)
        view(M̂2, 7:8, 1:6) .= zero(T)
        M̂2[7, 7] = M̂2[8, 8] = zero(T)
        M̂2[7, 8] = -one(T)
        M̂2[8, 7] = one(T)
        conserve_rank!(F2, M2, F̂2, M̂2, n, k, 6)

        for i in 1:6
            gd = G[k, i]/d
            for j in k:n
                G[j, i] -= l[j]*gd
            end
            for j in 1:k
                G[j, i] = 0
            end
        end
    end
    L[n, n] = sqrt(c[n])
end

function conserve_rank!(F, M, F̂, M̂, n, k, r)
    Q̂, R̂ = qr(view(F̂, k+1:n, 1:r+2)*M̂)
    if n-k ≥ r+2
        M̂ .= R̂*view(F̂, k+1:n, 1:r+2)'Q̂[:, 1:r+2]
        QRP = qr(M̂, ColumnNorm())
        view(F, k+1:n, 1:r) .= Q̂*QRP.Q[:, 1:r]
        # M .= (QRP.R*QRP.P'QRP.Q)[1:r, 1:r]
        M .= (QRP.Q'M̂*QRP.Q)[1:r, 1:r]
    elseif n-k ≥ r
        view(M̂, 1:n-k, 1:n-k) .= R̂*view(F̂, k+1:n, 1:r+2)'Q̂[:, 1:n-k]
        QRP = qr(view(M̂, 1:n-k, 1:n-k), ColumnNorm())
        view(F, k+1:n, 1:r) .= Q̂[:, 1:n-k]*QRP.Q[:, 1:r]
        # M .= (QRP.R*QRP.P'QRP.Q)[1:r, 1:r]
        M .= (QRP.Q'view(M̂, 1:n-k, 1:n-k)*QRP.Q)[1:r, 1:r]
    else
        view(M̂, 1:n-k, 1:n-k) .= R̂*view(F̂, k+1:n, 1:r+2)'Q̂[:, 1:n-k]
        QRP = qr(view(M̂, 1:n-k, 1:n-k), ColumnNorm())
        view(F, k+1:n, 1:n-k) .= Q̂[:, 1:n-k]*QRP.Q[1:n-k, 1:n-k]
        view(F, k+1:n, n-k+1:r) .= 0
        # view(M, 1:n-k, 1:n-k) .= (QRP.R*QRP.P'QRP.Q)[1:n-k, 1:n-k]
        view(M, 1:n-k, 1:n-k) .= QRP.Q'view(M̂, 1:n-k, 1:n-k)*QRP.Q
        view(M, n-k+1:r, 1:n-k) .= 0
        view(M, 1:n-k, n-k+1:r) .= 0
        view(M, n-k+1:r, n-k+1:r) .= 0
    end
end


## Tests

using ApproxFun, FastTransforms, Test



# W = Symmetric(randn(3, 3))
# X = SymTridiagonal(rand(3), rand(2))
# G = SobolevGramMatrix(W, X, 2)
# @test totalorder(G) == 2
# @test_throws "must be an integer" SobolevGramMatrix(W, X, 1.0)
# @test_throws "must be non-negative" SobolevGramMatrix(W, X, -1)


# function threshold!(A::AbstractArray, ϵ)
#     for i in eachindex(A)
#         if abs(A[i]) < ϵ A[i] = 0 end
#     end
#     A
# end

# n = 40
# N = 2*n-1

# X = Multiplication(Fun(x->x), Chebyshev())[1:N, 1:N]
# w0 = Fun(x->(1+0.5*cos(x))/sqrt(1-x^2), JacobiWeight(-0.5, -0.5, Chebyshev()))
# w1 = Fun(x->exp(x)*sqrt(1-x^2), JacobiWeight(0.5, 0.5, Chebyshev()))
# w = threshold!([sum(chebyshevt(j)*w0*chebyshevt(k)) + sum(chebyshevt(j)'*w1*chebyshevt(k)') for j in 0:N-1, k in 0:2], 1000eps())
# WD = threshold!([sum(chebyshevt(j)*w0*chebyshevt(k)) + sum(chebyshevt(j)'*w1*chebyshevt(k)') for j in 0:n-1, k in 0:n-1], 1000eps())

# W = SobolevGramMatrix(w, X)
# @test W ≈ WD
# norm(W - WD)/norm(W)

# G = compute_skew_generators(W)
# X = W.X
# s = totalorder(W)
# @test sum(binomial(s+1, i)*(X^(s+1-i))'*W*(-X)^i for i in 0:s+1) ≈ G*[zeros(s+1, s+1) I; -I zeros(s+1, s+1)]*G'

# for T in (Float64, BigFloat)
#     d = T(-1)..T(1)
#     w0 = Fun(x->1+x^2, Chebyshev(d))
#     w1 = Fun(x->1+2x^2, Chebyshev(d))
#     w2 = Fun(x->1+3x^2, Chebyshev(d))
#     w = [sum(chebyshevt(j)*w0*chebyshevt(k)) + sum(chebyshevt(j)'*w1*chebyshevt(k)') + sum(chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:N-1, k in 0:4]
#     X = Multiplication(Fun(x->x), Chebyshev(d))[1:N, 1:N]
#     WD = [sum(chebyshevt(j)*w0*chebyshevt(k)) + sum(chebyshevt(j)'*w1*chebyshevt(k)') + sum(chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:n-1, k in 0:n-1]

#     W = SobolevGramMatrix(w, X)
#     @test W ≈ WD
#     @show norm(W - WD)/norm(W)

#     G = compute_skew_generators(W)
#     X = W.X
#     s = totalorder(W)
#     println(s)
#     @test sum(binomial(s+1, i)*(X^(s+1-i))'*W*(-X)^i for i in 0:s+1) ≈ G*[zeros(s+1, s+1) I; -I zeros(s+1, s+1)]*G'

#     F = cholesky(W)
#     @show norm(W, 2)
#     @show norm(inv(W), 2)
#     @show cond(W, 2)
#     @show cond(WD, 2)
#     @show cond(F.L, 2)
#     @show norm(W-F.L*F.L')/norm(W)
#     @test W ≈ F.L*F.L'
# end

function main(n::Int) 
    N = 2*n - 1
    #d = big(-1.0)..big(1.0)
    #d = -1.0..1.0
    S = Jacobi(0.123, 0.456)
    # SS = JacobiWeight(0.0, 0.5, Jacobi(0.123, 0.456, -1..(-0.5)))∪JacobiWeight(0.5, 0.25, Jacobi(0.123, 0.456, -0.5..(-0.25)))∪JacobiWeight(0.25, -0.25, Jacobi(0.123, 0.456, -0.25..0.25))∪JacobiWeight(-0.25, -0.5, Jacobi(0.123, 0.456, 0.25..0.5))∪JacobiWeight(-0.5, 0.0, Jacobi(0.123, 0.456, 0.5..1))
    # SSS = JacobiWeight(0.0, 2/3, Jacobi(0.123, 0.456, -1..(-2/3)))∪JacobiWeight(2/3, 1/3, Jacobi(0.123, 0.456, -2/3..(-1/3)))∪JacobiWeight(1/3, 1.0, Jacobi(0.123, 0.456, -1/3..0))∪JacobiWeight(1.0, -1/3, Jacobi(0.123, 0.456, 0..1/3))∪JacobiWeight(-1/3, -2/3, Jacobi(0.123, 0.456, 1/3..2/3))∪JacobiWeight(-2/3, 0.0, Jacobi(0.123, 0.456, 2/3..1))
    # SSSS = JacobiWeight(0.0, 0.8, Jacobi(0.123, 0.456, -1..(-0.8)))∪JacobiWeight(0.8, 0.4, Jacobi(0.123, 0.456, -0.8..(-0.4)))∪JacobiWeight(0.4, -0.4, Jacobi(0.123, 0.456, -0.4..0.4))∪JacobiWeight(-0.4, -0.8, Jacobi(0.123, 0.456, 0.4..0.8))∪JacobiWeight(-0.8, 0.0, Jacobi(0.123, 0.456, 0.8..1))
    p = j->Fun(S, [zeros(j); 1.0])
    # p1 = j->Fun(SS, [zeros(j); 1.0])
    # p2 = j->Fun(SSS, [zeros(j); 1.0])
    # p3 = j->Fun(SSSS, [zeros(j); 1.0])
    fgS = TestBandedSobolevInnerProduct() 
    μ = fgS.μ

    #w0 = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, SS)
    #w1 = Fun(x -> abs(x-2/3)^(-2/3)*abs(x-1/3)^(-1/3)*x*abs(x+1/3)^(1/3)*abs(x+2/3)^(2/3), SSS)
    #w2 = Fun(x -> abs(x-0.8)^(-0.8)*abs(x-0.4)^(-0.4)*abs(x + 0.4)^(0.4)*abs(x + 0.8)^(0.8), SSSS)

    w0 = μ[1, 1]
    w1 = μ[2, 2]
    w2 = μ[2, 3] 

    w01 = μ[1, 2]
    w10 = μ[2, 1] 
    w02 = μ[1, 3] 
    w20 = μ[3, 1] 
    w12 = μ[2, 3] 
    w21 = μ[3, 2]
    # w01 = Fun(x->(1 - x^2)/(1 + x^2), S)
    # w10 = Fun(x->(1 - x^2), S)
    # w02 = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S)
    # w20 = Fun(x->(1 - x^2)^2, S)
    # w12 = Fun(x->(1 - x^2)^2, S)
    # w21 = Fun(x->(1 - x^2)^2, S)



    W0 = threshold!([sum(p(j)*w0*p(k)) for j in 0:N-1, k in 0:4], 100eps())
    #println("Check")
    W1 = threshold!([sum(p(j)'*w1*p(k)') for j in 0:N-1, k in 0:4], 100eps())
    #println("Check")
    W01 = threshold!([sum(p(j)*w01*p(k)') for j in 0:N-1, k in 0:4], 100eps())
    W10 = threshold!([sum(p(j)'*w10*p(k)) for j in 0:N-1, k in 0:4], 100eps())
    W02 = threshold!([sum(p(j)*w02*p(k)'') for j in 0:N-1, k in 0:4], 100eps())
    W20 = threshold!([sum(p(j)''*w20*p(k)) for j in 0:N-1, k in 0:4], 100eps())
    W12 = threshold!([sum(p(j)'*w12*p(k)'') for j in 0:N-1, k in 0:4], 100eps())
    W21 = threshold!([sum(p(j)''*w21*p(k)') for j in 0:N-1, k in 0:4], 100eps())
    W2 = threshold!([sum(p(j)''*w2*p(k)'') for j in 0:N-1, k in 0:4], 100eps())
    #println("Check")
    w = W0 + W1 + W2 + W01 + W10 + W02 + W20 + W12 + W21
    #println("Check")
    X = Multiplication(Fun(x->x), S)[1:N, 1:N]
    #WD = [sum(p(j)*w0*p(k)) + sum(p(j)'*w1*p(k)') + sum(p(j)''*w2*p(k)'') for j in 0:n-1, k in 0:n-1]

    display(w)

    #heatmap(log10.(abs.(w)))

    #heatmap(log10.(abs.(W0)))
    #heatmap(log10.(abs.(W1)))
    #heatmap(log10.(abs.(W2)))

    W = BandedSobolevGramMatrix(w, X, 2)

    #display(W.W)
    #display(WD)

    #display(eigen(W.W)) 
    #display(eigen(WD))

    R = cholesky(W.W)
    #@time WB, V1 = BandedSobolevGramMatrix(w, X, 6)

    #display(WB)
    #display(WD)
    #@test W ≈ WD

    return R

    #eigen(W)
    #@test WB ≈ WD
    #@test V[1:n, 1:n] ≈ Matrix(V1)[1:n, 1:n]
    #norm(W - WD)/norm(W)
    #norm(WB - WD)/norm(W)

    #heatmap(log10.(abs.(WB - WD)))
    #display(W)
    #display(WD)
    #heatmap(log10.(abs.(Matrix(W))))
    #plt = heatmap(log10.(abs.(WD)))

    #Plots.savefig("bandednondiagonalheatmap1.png")
    #norm(V - Matrix(V1))/norm(V)

    #heatmap(log10.(abs.(V - Matrix(V1))))

   
end

function main2(n::Int)
    N = 2*n - 1 
    S = ApproxFun.Jacobi(0.123, 0.456) 
    fgS = TestSobolevInnerProduct(S) 

    W = SobolevGramMatrix(Float64, fgS, n, true)
end

function main3(n::Int)
    N = 2*n - 1 
    S = ApproxFun.Jacobi(0.123, 0.456) 
    fgS = TestSobolevInnerProduct(S) 

    W00 = threshold!([sum(p(j)*w0*p(k)) for j in 0:N-1, k in 0:4], 100eps())
    #println("Check")
    W11 = threshold!([sum(p(j)'*w1*p(k)') for j in 0:N-1, k in 0:4], 100eps())
    #println("Check")
    W01 = threshold!([sum(p(j)*w01*p(k)') for j in 0:N-1, k in 0:4], 100eps())
    W10 = threshold!([sum(p(j)'*w10*p(k)) for j in 0:N-1, k in 0:4], 100eps())
    W02 = threshold!([sum(p(j)*w02*p(k)'') for j in 0:N-1, k in 0:4], 100eps())
    W20 = threshold!([sum(p(j)''*w20*p(k)) for j in 0:N-1, k in 0:4], 100eps())
    W12 = threshold!([sum(p(j)'*w12*p(k)'') for j in 0:N-1, k in 0:4], 100eps())
    W21 = threshold!([sum(p(j)''*w21*p(k)') for j in 0:N-1, k in 0:4], 100eps())
    W22 = threshold!([sum(p(j)''*w2*p(k)'') for j in 0:N-1, k in 0:4], 100eps())

    W = SobolevGramMatrix(Float64, fgS, n)
end

function checksobolevgram(n::Int)
    N = 2*n - 1
    #S = ApproxFun.Jacobi(0.123, 0.456)  
    S = ApproxFun.Legendre()
    fgS = TestSobolevInnerProduct()
    #moments = TestSobolevMoments(Float64, n)
    #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1) 

    #p = j->Fun(S, [zeros(j); 1.0]) 

    w0 = fgS.μ[1, 1].μ 
    w1 = fgS.μ[2, 2].μ
    w2 = fgS.μ[3, 3].μ

    #W0 = [sum(p(j)*w0*p(k)) for j in 0:n-1, k in 0:n-1]
    #W1 = [sum(p(j)'*w1*p(k)') for j in 0:n-1, k in 0:n-1]
    #W2 = [sum(p(j)''*w2*p(k)'') for j in 0:n-1, k in 0:n-1]
    w = [sum(ApproxFun.legendre(j)*w0*ApproxFun.legendre(k) + ApproxFun.legendre(j)'*w1*ApproxFun.legendre(k)' + ApproxFun.legendre(j)''*w2*ApproxFun.legendre(k)'') for j in 0:N-1, k in 0:4]
    #X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    @time W = SobolevGramMatrix(w, S, n; classical=false, diag=false, auto=false)

    #HW, HR = hsobolevchebyshev(Float64, fgS, n)

    #WD = [sum(chebyshevt(j)*w0*chebyshevt(k) + chebyshevt(j)'*w1*chebyshevt(k)' + chebyshevt(j)''*w2*chebyshevt(k)'') for j in n-20:n-1, k in n-20:n-1]

    # display(W0)
    # display(W1)
    # display(W2)
    # display(WD)

    WD = [sum(ApproxFun.legendre(j)*w0*ApproxFun.legendre(k) + ApproxFun.legendre(j)'*w1*ApproxFun.legendre(k)' + ApproxFun.legendre(j)''*w2*ApproxFun.legendre(k)'') for j in 0:n-1, k in 0:n-1]

    v = rand(T, n)

    return [norm(W.W*v - WD*v, 2)/norm(WD*v, 2), norm(W.W*v - WD*v, Inf)/norm(WD*v, Inf)]
end

function checksobolevgramfast(n::Int)
    N = 2*n - 1
    #S = ApproxFun.Jacobi(0.123, 0.456)  
    S = ApproxFun.Chebyshev()
    fgS = TestSobolevInnerProduct()
    moments = TestSobolevMoments()
    #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1) 

    p = j->Fun(S, [zeros(j); 1.0]) 

    w0 = fgS.μ[1, 1] 
    w1 = fgS.μ[2, 2]
    w2 = fgS.μ[3, 3]

    #W0 = [sum(p(j)*w0*p(k)) for j in 0:n-1, k in 0:n-1]
    #W1 = [sum(p(j)'*w1*p(k)') for j in 0:n-1, k in 0:n-1]
    #W2 = [sum(p(j)''*w2*p(k)'') for j in 0:n-1, k in 0:n-1]
    w = [sum(chebyshevt(j)*w0*chebyshevt(k) + chebyshevt(j)'*w1*chebyshevt(k)' + chebyshevt(j)''*w2*chebyshevt(k)'') for j in 0:N-1, k in 0:4]
    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    W = SobolevGramMatrix(w, X)

    HW, HR = hsobolevchebyshev(moments)

    #WD = [sum(chebyshevt(j)*w0*chebyshevt(k) + chebyshevt(j)'*w1*chebyshevt(k)' + chebyshevt(j)''*w2*chebyshevt(k)'') for j in n-20:n-1, k in n-20:n-1]

    # display(W0)
    # display(W1)
    # display(W2)
    # display(WD)

    return norm(W[n-19:n, n-19:n] - WD)/norm(WD)
end

function checksobolevgramfast2(n::Int) 
    N = 2*n - 1
    S = ApproxFun.Jacobi(0.123, 0.456)  
    fgS = TestSobolevInnerProduct(S)
    #WD = gramsubmatrix(fgS, 0, n - 1, 0, n - 1) 

    p = j->Fun(S, [zeros(j); 1.0]) 

    q = p(n - 1)

    w0 = fgS.μ[1, 1] 
    w1 = fgS.μ[2, 2]
    w2 = fgS.μ[3, 3]

    @time w = [sum(p(j)*w0*p(k) + p(j)'*w1*p(k)' + p(j)''*w2*p(k)'') for j in 0:N-1, k in 0:4]
    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    @time W = SobolevGramMatrix(w, X)

    #W0 = [sum(p(j)*w0*p(k)) for j in 0:n-1, k in 0:n-1]
    #W1 = [sum(p(j)'*w1*p(k)') for j in 0:n-1, k in 0:n-1]
    #W2 = [sum(p(j)''*w2*p(k)'') for j in 0:n-1, k in 0:n-1]

    @time WD = [sum(p(j)*w0*q + p(j)'*w1*q' + p(j)''*w2*q'') for j in 0:n-1]

    # display(W0)
    # display(W1)
    # display(W2)
    # display(WD)

    return norm(W.W[:, n:n] - WD)/norm(WD)
end

function teststablesobolevgram(n::Int) 
    WD = checksobolevgram(n)
    W = main2(n).W 

    return (W - WD)./WD
end

function teststablesobolevgramfast(n::Int) 
    WD = checksobolevgramfast(n) 
    W = main2(n).W[n-19:n, n-19:n]
    return norm(W - WD)/norm(WD)
end

function teststablesobolevgramfast2(n::Int)
    WD = checksobolevgramfast2(n)
    W = main2(n).W[:, n]  
    return norm(W - WD)/norm(WD)
end

function bandedheatmap(n::Int) 
    N = 2*n - 1
    S = Jacobi(0, 0) 
    μ = Matrix{Fun}(undef, 3, 3) 
    
    μ[1, 1] = Fun(x->100, S) 
    μ[2, 1] = Fun(x->0, S) 
    μ[1, 2] = Fun(x->0, S) 
    μ[3, 1] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S)
    μ[2, 2] = Fun(x->100*(1 - x^2), S) 
    μ[1, 3] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S) 
    μ[3, 2] = Fun(x->(1 - x^2)^2, S) 
    μ[2, 3] = Fun(x->(1 - x^2)^2, S)  
    μ[3, 3] = Fun(x->100*(1 - x^2)^2, S)  

    w0 = μ[1, 1]
    w1 = μ[2, 2]
    w2 = μ[2, 3] 

    w01 = μ[1, 2]
    w10 = μ[2, 1] 
    w02 = μ[1, 3] 
    w20 = μ[3, 1] 
    w12 = μ[2, 3] 
    w21 = μ[3, 2]
    # w01 = Fun(x->(1 - x^2)/(1 + x^2), S)
    # w10 = Fun(x->(1 - x^2), S)
    # w02 = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S)
    # w20 = Fun(x->(1 - x^2)^2, S)
    # w12 = Fun(x->(1 - x^2)^2, S)
    # w21 = Fun(x->(1 - x^2)^2, S)
    p = j->Fun(S, [zeros(j); 1.0])


    W0 = [sum(p(j)*w0*p(k)) for j in 0:N-1, k in 0:4]
    #println("Check")
    W1 = [sum(p(j)'*w1*p(k)') for j in 0:N-1, k in 0:4]
    #println("Check")
    W01 = [sum(p(j)*w01*p(k)') for j in 0:N-1, k in 0:4]
    W10 = [sum(p(j)'*w10*p(k)) for j in 0:N-1, k in 0:4]
    W02 = [sum(p(j)*w02*p(k)'') for j in 0:N-1, k in 0:4]
    W20 = [sum(p(j)''*w20*p(k)) for j in 0:N-1, k in 0:4]
    W12 = [sum(p(j)'*w12*p(k)'') for j in 0:N-1, k in 0:4]
    W21 = [sum(p(j)''*w21*p(k)') for j in 0:N-1, k in 0:4]
    W2 = [sum(p(j)''*w2*p(k)'') for j in 0:N-1, k in 0:4]
    #println("Check")
    w = W0 + W1 + W2 + W01 + W10 + W02 + W20 + W12 + W21
    #println("Check")
    X = Multiplication(Fun(x->x), S)[1:N, 1:N]

    W = BandedSobolevGramMatrix(w, X, 5)

    #W0 = [sum(p(j)*w0*p(k)) for j in 0:n-1, k in 0:n-1]
    #W1 = [sum(p(j)'*w1*p(k)') for j in 0:n-1, k in 0:n-1]
    #W2 = [sum(p(j)''*w2*p(k)'') for j in 0:n-1, k in 0:n-1] 

    
    return W
end
#*
function bandedheatmap2(n::Int)
    N = 2*n - 1
    S = Jacobi(0.123, 0.456) 
    μ = Vector{Fun}(undef, 3) 

    y = 1 - x 
    z = 1 + x
    
    μ[1] = Fun(x->(100 + 4*(1 - x^2)*(5 + 5x^2 + x^3) - 8x^2*(5 + 5x^2 + x^3) + 4x*(1 - x^2)*(10x + 3x^2) - (1 - x^2)^2*(10 + 6x))*(1 - x)^0.456*(1 + x)^0.123, S) 
    #μ[2, 1] = Fun(x->0, S) 
    #μ[1, 2] = Fun(x->0, S) 
    #μ[3, 1] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S)
    μ[2] = Fun(x->(100*(1 - x^2) - 4x*(1 - x^2) - 2*(1 - x^2)^2*(5 + 5x^2 + x^3))*(1 - x)^0.456*(1 + x)^0.123, S) 
    #μ[1, 3] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S) 
    #μ[3, 2] = Fun(x->(1 - x^2)^2, S) 
    #μ[2, 3] = Fun(x->(1 - x^2)^2, S)  
    μ[3] = Fun(x->100*(1 - x^2)^2*(1 - x)^0.456*(1 + x)^0.123, S) 

    println("Ready")

    fgS = DiagonalSobolevInnerProduct(μ, S)

    W = BandedSobolevGramMatrix(Float64, fgS, n, [5, 5, 0], true)

    #w0 = [sum(p(j)*w0*p(k)) for j in 0:N-1, k in 0:1]  

    return W
end

function densew(n::Int) 
    N = 2*n - 1
    S = Legendre() 
    μ = Vector{Fun}(undef, 3) 
    
    #μ[1] = Fun(x->(100 + 4*(1 - x^2)*(5 + 5x^2 + x^3) - 8x^2*(5 + 5x^2 + x^3) + 4x*(1 - x^2)*(10x + 3x^2) - (1 - x^2)^2*(10 + 6x))*(1 - x)^0.456*(1 + x)^0.123, S) 
    #μ[2, 1] = Fun(x->0, S) 
    #μ[1, 2] = Fun(x->0, S) 
    #μ[3, 1] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S)
    #μ[2] = Fun(x->(100*(1 - x^2) - 4x*(1 - x^2) - 2*(1 - x^2)^2*(5 + 5x^2 + x^3))*(1 - x)^0.456*(1 + x)^0.123, S) 
    #μ[1, 3] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S) 
    #μ[3, 2] = Fun(x->(1 - x^2)^2, S) 
    #μ[2, 3] = Fun(x->(1 - x^2)^2, S)  
    #μ[3] = Fun(x->100*(1 - x^2)^2*(1 - x)^0.456*(1 + x)^0.123, S) 

    μ = Matrix{Fun}(undef, 3, 3) 

    μ[1, 1] = Fun(x->(5 + 2*sin(x) + 3*cos(x)^2), S)
    μ[2, 2] = Fun(x->(((1 + 2x^6)*(1 + x^2))), S) 
    μ[3, 3] = Fun(x->(exp(x)*log(x + 3)), S)

    # w0 = μ[1]
    # w1 = μ[2] 
    # w2 = μ[3]

    p = j->Fun(S, [zeros(j); 1.0]) 

    W00 = threshold!([sum(p(j)*μ[1, 1]*p(k)) for j in 0:n-1, k in 0:n - 1], 100eps()) 
    # W01 = threshold!([sum(p(j)*μ[1, 2]*p(k)') for j in 0:n-1, k in 0:n - 1], 100eps())
    # W10 = threshold!([sum(p(j)'*μ[2, 1]*p(k)) for j in 0:n-1, k in 0:n - 1], 100eps())
    # W02 = threshold!([sum(p(j)*μ[1, 3]*p(k)'') for j in 0:n-1, k in 0:n - 1], 100eps())
    W11 = threshold!([sum(p(j)'*μ[2, 2]*p(k)') for j in 0:n-1, k in 0:n - 1], 100eps())
    # W20 = threshold!([sum(p(j)''*μ[3, 1]*p(k)) for j in 0:n-1, k in 0:n - 1], 100eps())
    # W12 = threshold!([sum(p(j)'*μ[2, 3]*p(k)'') for j in 0:n-1, k in 0:n - 1], 100eps())
    # W21 = threshold!([sum(p(j)''*μ[3, 2]*p(k)') for j in 0:n-1, k in 0:n - 1], 100eps())
    W22 = threshold!([sum(p(j)''*μ[3, 3]*p(k)'') for j in 0:n-1, k in 0:n - 1], 100eps())
    #W1 = threshold!([sum(p(j)'*w1*p(k)') for j in 0:n-1, k in 0:n - 1], 100eps()) 
    #W2 = threshold!([sum(p(j)''*w2*p(k)'') for j in 0:n-1, k in 0:n - 1], 100eps())   
    # println("W00")
    # display(W00)
    # println("W01")
    # display(W01)
    # println("W10")
    # display(W10)
    # println("W02")
    # display(W02)
    # println("W11")
    # display(W11)
    # println("W20")
    # display(W20)
    # println("W12")
    # display(W12)
    # println("W21")
    # display(W21)
    # println("W22")
    # display(W22)

    return W00 + W11 + W22
end

function bandedw(n::Int) 
    N = 2*n - 1
    S = Legendre()
    μ = Vector{Fun}(undef, 3) 
    
    # μ[1] = Fun(x->(100 + 4*(1 - x^2)*(5 + 5x^2 + x^3) - 8x^2*(5 + 5x^2 + x^3) + 4x*(1 - x^2)*(10x + 3x^2) - (1 - x^2)^2*(10 + 6x)), S) 
    # μ[2, 1] = Fun(x->0, S) 
    # μ[1, 2] = Fun(x->0, S) 
    # μ[3, 1] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S)
    # μ[2] = Fun(x->(100*(1 - x^2) - 4x*(1 - x^2) - 2*(1 - x^2)^2*(5 + 5x^2 + x^3)), S) 
    # μ[1, 3] = Fun(x->(1 - x^2)^2*(5 + 5x^2 + x^3), S) 
    # μ[3, 2] = Fun(x->(1 - x^2)^2, S) 
    # μ[2, 3] = Fun(x->(1 - x^2)^2, S)  
    # μ[3] = Fun(x->100*(1 - x^2)^2, S) 

    μ[1] = Fun(x->1 + x^2 - x^3 + x^4, S)
    μ[2] = Fun(x->(3 - x^5 + 2x^6)*(1 - x^2), S)
    μ[3] = Fun(x->(1 + x^2 + 2x^4 + x^5)*(1 - x^2)^2, S)

    display(μ[1])
    display(μ[2]) 
    display(μ[3])

    w0 = μ[1]
    w1 = μ[2] 
    w2 = μ[3]

    W0 = BandedMatrix(Zeros(n, n), (6, 6))
    W1 = BandedMatrix(Zeros(n, n), (6, 6))
    W2 = BandedMatrix(Zeros(n, n), (6, 6)) 

    p = j->Fun(S, [zeros(j); 1.0]) 

    for i in 1:n 
        for j in -6:6
            if 1 <= i + j && i + j <= n 
                W0[i, i + j] = threshold!(sum(p(i - 1)*w0*p(i + j - 1)), 100eps())
                W1[i, i + j] = threshold!(sum(p(i - 1)'*w1*p(i + j - 1)'), 100eps())
                W2[i, i + j] = threshold!(sum(p(i - 1)''*w2*p(i + j - 1)''), 100eps())
            end
        end 
    end

    return W0 + W1 + W2
end

function sobolevtransform(T::Type, fgS::fgST, n::Int; classical=false, diag=false, auto=true) where fgST <: SobolevInnerProduct 
    println("Constructing the Gram matrix:")
    @time W = SobolevGramMatrix(T, fgS, n; classical, diag, auto)
    println("Cholesky")
    @time R = cholesky(Symmetric(W.W)).U 

    return R
end

function sobolevtransform(moments::Matrix{Vector{T}}, S::ST, n::Int; classical=false, diag=false, auto=true) where {T, ST <: Space}
    @time W = SobolevGramMatrix(moments, S, n; classical, diag, auto)
    @time R = cholesky(Symmetric(W.W)).U 

    return R
end

function sobolevtransform(moments::Matrix{T}, S::ST, n::Int; classical=false, diag=false, auto=true) where {T, ST <: Space} 
    @time W = SobolevGramMatrix(moments, S, n; classical, diag, auto)
    @time R = cholesky(Symmetric(W.W)).U 

    return R
end

function bandedsobolevtransform(T::Type, fgS::fgST, n::Int, b::Int; classical=false, diag=false, auto=true) where fgST <: SobolevInnerProduct 
    println("start")
    @time W = BandedSobolevGramMatrix(T, fgS, n, b; classical, diag, auto)
    #display(W.W)
    #display(eigen(W.W))
    #display(eigen(Symmetric(W.W)))
    #display(eigen(W))
    R = cholesky(Symmetric(W.W)).U

    (l, u) = bandwidths(R)

    R = UpperTriangular(BandedMatrix(R, (0, u)))

    #display(R)

    #display(R)

    return R
end

function bandedsobolevtransform(moments::Matrix{Vector{T}}, S::ST, n::Int, b::Int; classical=false, diag=false, auto=true) where {T, ST <: Space} 
    @assert classical && !diag
    W = BandedSobolevGramMatrix(moments, S, n, b; classical, diag, auto)
    R = cholesky(Symmetric(W.W)).U

    (l, u) = bandwidths(R)

    R = UpperTriangular(BandedMatrix(R, (0, u)))

    #display(R)

    return R
end 

function bandedsobolevtransform(moments::Matrix{T}, S::ST, n::Int, b::Int; classical=false, diag=false, auto=true) where {T, ST <: Space} 
    @assert !classical
    W = BandedSobolevGramMatrix(moments, S, n, b; classical, diag, auto)
    R = cholesky(Symmetric(W.W)).U

    (l, u) = bandwidths(R)

    R = UpperTriangular(BandedMatrix(R, (0, u)))

    #display(R)

    return R
end 

function bandedsobolevtransform(moments::Diagonal{Vector{T}}, S::ST, n::Int, b::Int; classical=false, diag=false, auto=true) where {T, ST <: Space} 
    @assert classical && diag

    W = BandedSobolevGramMatrix(moments, S, n, b; classical, diag, auto)
    R = cholesky(Symmetric(W.W)).U

    (l, u) = bandwidths(R)

    R = UpperTriangular(BandedMatrix(R, (0, u)))

    return R
end

function δ(j::Int, k::Int) 
    if j == k 
        return 1 
    else 
        return 0 
    end 
end

function gautschi(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct 
    @time moments = computemoments(T, fgS, n + 1)  
    s = totalorder(fgS)

    ν = zeros(T, 2*n, s + 1)

    c = zeros(T, 2*n)

    #c[j + 1] = factorial(j)/(2^j*pochhammer(1/2, j))

    c[1] = 1 
    for j in 1:2*n - 1
        c[j + 1] = c[j]*j/(2*(1/2 + j - 1))
    end

    #display(c[2] - factorial(1)/(2^1*pochhammer(1/2, 1)))
    #display(c[3] - factorial(2)/(2^2*pochhammer(1/2, 2)))
    #display(c[4] - factorial(3)/(2^3*pochhammer(1/2, 3)))

    for i in 0:div(s, 2) 
        for j in 0:2*n - 1 
            ν[j + 1, i + 1] = moments[i + 1, i + 1][j + 1]*c[j + 1]
        end
    end 

    #if we want accurate results we also need to scale these moments by the leading coefficients of the Legendre polynomials 
    #k_n = 2^n(1/2)_n/n!
    

    #the polynomials are monic here, so we need to get the monic recurrence relation from dlmf.nist.gov
    #we have p_{k + 1}(x) = (x - a_k)p_k(x) - b_kp_{k - 1}(x) where a_n = 0 and b_n = n^2/(4n^2 - 1) for the Legendre polynomials
    a = zeros(T, 2*n - 1)
    b = zeros(T, 2*n)
    for i in 0:2*n - 1 
        b[i + 1] = i^2/(4i^2 - 1) 
    end

    @time β = modifiedchebyshevalgorithm(ν, a, b, div(s, 2), n)
    return β
end
#for Legendre polynomials only
function gautschi(moments::Matrix{Vector{T}}, n::Int) where {T, fgST <: SobolevInnerProduct}
    #@time moments = computemoments(T, fgS, n + 1)  
    s = totalorder(fgS)

    ν = zeros(T, 2*n, s + 1)

    c = zeros(T, 2*n)

    #c[j + 1] = factorial(j)/(2^j*pochhammer(1/2, j))

    c[1] = 1 
    for j in 1:2*n - 1
        c[j + 1] = c[j]*j/(2*(1/2 + j - 1))
    end

    #display(c[2] - factorial(1)/(2^1*pochhammer(1/2, 1)))
    #display(c[3] - factorial(2)/(2^2*pochhammer(1/2, 2)))
    #display(c[4] - factorial(3)/(2^3*pochhammer(1/2, 3)))

    for i in 0:div(s, 2) 
        for j in 0:2*n - 1 
            ν[j + 1, i + 1] = moments[i + 1, i + 1][j + 1]*c[j + 1]
        end
    end 

    #if we want accurate results we also need to scale these moments by the leading coefficients of the Legendre polynomials 
    #k_n = 2^n(1/2)_n/n!
    

    #the polynomials are monic here, so we need to get the monic recurrence relation from dlmf.nist.gov
    #we have p_{k + 1}(x) = (x - a_k)p_k(x) - b_kp_{k - 1}(x) where a_n = 0 and b_n = n^2/(4n^2 - 1) for the Legendre polynomials
    a = zeros(T, 2*n - 1)
    b = zeros(T, 2*n)
    for i in 0:2*n - 1 
        b[i + 1] = i^2/(4i^2 - 1) 
    end

    β = modifiedchebyshevalgorithm(ν, a, b, div(s, 2), n)
    return β
end


function modifiedchebyshevalgorithm(ν::Matrix{T}, a::Vector{T}, b::Vector{T}, s::Int, n::Int) where T
    #s = totalorder(fgS)/2
    N = 2*n - 1
    β = zeros(T, n, n)
    #a = zeros(T, 2*n - 1)
    #b = zeros(T, 2*n)
    #ν = zeros(T, 2*n, s + 1)
    σ = zeros(T, n, 2*n)
    μ = zeros(T, n - 1, 2*n - 1, s + 1, s + 1, s + 1)
    τ = zeros(T, 2*n - 1, 2*n - 1)

    #display(μ)
    #Initialization
    for ℓ in 0:2*n - 1
        σ[1, ℓ + 1] = ν[ℓ + 1]
    end 

    β[1, 1] = σ[1, 2]/σ[1, 1] + a[1]

    if n == 1 
        return β 
    end 

    τ[1, 2] = 1 


    for k in 1:2*n - 3
        τ[1, k + 2] = τ[2, k + 1]*b[2] + τ[1, k + 1]*(a[2] - a[k + 1]) - b[k + 1]τ[1, k] + δ(1, k + 1)
        for j in 1:k 
            τ[j + 1, k + 2] = τ[j, k + 1] + τ[j + 2, k + 1]*b[j + 2] + τ[j + 1, k + 1]*(a[j + 1] - a[k + 1]) - b[k + 1]τ[j + 1, k] + δ(j + 1, k + 1)
        end 
    end 

    for i in 1:s 
        for u in 0:i 
            for v in 0:i
                for k in 0:(2n - 2) 
                    if u == 0
                        if v == 0 
                            μ[1, k + 1, i + 1, u + 1, v + 1] = ν[k + 1, i + 1]
                        else 
                            for j in v-1:k-1
                                μ[1, k + 1, i + 1, u + 1, v + 1] = μ[1, k + 1, i + 1, u + 1, v + 1] + τ[j + 1, k + 1]*μ[1, j + 1, i + 1, 1, v]
                            end  
                        end 
                    else 
                        μ[1, k + 1, i + 1, u + 1, v + 1] = 0
                    end
                end 
            end 
        end 
    end
    #Algorithm 
    for k in 1:n - 1 
        for ℓ in k:2n-k-1
            sum1 = 0 
            for i in 1:s 
                sum1 = sum1 + i*(μ[k, ℓ + 1, i + 1, i, i + 1] - μ[k, ℓ + 1, i + 1, i + 1, i])
            end
            sum2 = 0 
            for j in 0:k - 1 
                sum2 = sum2 + β[j + 1, k]*σ[k - j, ℓ + 1]
            end
            σ[k + 1, ℓ + 1] = σ[k, ℓ + 2] + a[ℓ + 1]*σ[k, ℓ + 1] + b[ℓ + 1]*σ[k, ℓ] + sum1 - sum2
        end 
        β[1, k + 1] = σ[k + 1, k + 2]/σ[k + 1, k + 1] + a[k + 1] - σ[k, k + 1]/σ[k, k]
        for j in k-1:-1:1 
            sum = 0 
            for ℓ in j:k-1 
                sum = sum + β[ℓ - j + 1, ℓ + 1]*σ[ℓ + 1, k + 1]/σ[ℓ + 1, ℓ + 1]
            end
            β[k - j + 1, k + 1] = σ[j + 1, k + 2]/σ[j + 1, j + 1] + a[k + 1]*σ[j + 1, k + 1]/σ[j + 1, j + 1] + b[k + 1]*σ[j + 1, k]/σ[j + 1, j + 1] - σ[j, k + 1]/σ[j, j] - sum 
        end 
        sum = 0
        for ℓ in 0:k - 1 
            sum = sum + β[ℓ + 1, ℓ + 1]*σ[ℓ + 1, k + 1]/σ[ℓ + 1, ℓ + 1] 
        end
        β[k + 1, k + 1] = σ[1, k + 2]/σ[1, 1] + a[k + 1]*σ[1, k + 1]/σ[1, 1] + b[k + 1]*σ[1, k]/σ[1, 1]
        if k < n - 1 
            for i in 1:s 
                for u in 0:i 
                    for v in 0:i 
                        for ℓ in k:2*n - k - 2 
                            sum = 0
                            for j in 0:k - 1 - u 
                                sum = sum + β[j + 1, k]*μ[k - j, ℓ + 1, i + 1, u + 1, v + 1]
                            end
                            uterm = 0
                            if u != 0 
                                uterm = u*μ[k, ℓ + 1, i + 1, u, v + 1] 
                            end 
                            vterm = 0 
                            if v != 0 
                                vterm = v*μ[k, ℓ + 1, i + 1, u + 1, v] 
                            end 
                            μ[k + 1, ℓ + 1, i + 1, u + 1, v + 1] = μ[k, ℓ + 2, i + 1, u + 1, v + 1] + a[ℓ + 1]*μ[k, ℓ + 2, i + 1, u + 1, v + 1] + b[ℓ + 1]*μ[k, ℓ, i + 1, u + 1, v + 1] + uterm - vterm - sum
                        end
                    end
                end
            end
        end
    end
    return β
end



#W = main(60)
#heatmap(log10.(abs.(WD)))
#display(WD[1:20, 1:20])

# t = zeros(Float64, 20)

# for n in 50:50:1000
#     R = @timed main(n)
# end

# display(t)
# display(t[1:10])
# display(t[11:20])


# G = compute_skew_generators(W)
# X = W.X
# s = totalorder(W)
# @test sum(binomial(s+1, i)*(X^(s+1-i))'*W*(-X)^i for i in 0:s+1) ≈ G*[zeros(s+1, s+1) I; -I zeros(s+1, s+1)]*G'

#nn = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]
# t = [0.0006234, 0.0022388, 0.0022686, 0.0072867, 0.0109908, 0.0111512, 0.0167618, 0.0185913, 0.0238709, 0.0326354, 0.1110687, 0.0482139, 0.0555949, 0.3783528, 0.0666835, 0.4742821, 0.1022079, 0.0921186, 0.1403886, 0.54715]
# tt = [0.0006234, 0.0022388, 0.0022686, 0.0072867, 0.0109908, 0.0111512, 0.0167618, 0.0185913, 0.0238709, 0.0326354, 0.0432609, 0.0482139, 0.0555949, 0.060192, 0.0666835, 0.0822928, 0.1016674, 0.1047733, 0.11291950, 0.1338008]
# nnn = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]

# trend = nnn -> nnn^2

# PyPlot.clf()
# PyPlot.xlabel("n")
# PyPlot.ylabel("Execution Time (sec)")
# PyPlot.xticks([50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000])
# PyPlot.grid(:true)
# PyPlot.scatter(nnn, tt)
# PyPlot.plot(nnn, trend.(nnn).*(tt[end]/trend(nnn[end])))
# PyPlot.legend(["Sobolev-Gram matrix construction", "\$\\mathcal{O}(s^2n^2)\$"])

#t800 = main(1000)
#display(t800)

#nn = [260, 516, 1028, ]
#figuring out how we want to present this
using LinearAlgebra, ApproxFun

function threshold!(A::AbstractArray, ϵ)
    for i in eachindex(A)
        if abs(A[i]) < ϵ A[i] = 0 end
    end
    A
end
#kludge for fast moment computation
# struct OneTermFun{T, ST<:Space} 
#     a::T 
#     S::ST 

#     function OneTermFun{T, ST}(a::T, S::ST) where {T, ST<:Space} 
#         new{T, ST}(a, S)
#     end
# end

# OneTermFun(a::T, S::ST) where {T, ST<:Space} = OneTermFun{T, ST}(a, S)

struct DifferentialEquation{aT<:Fun, bT<:Fun, ST<:Space}
    a::aT 
    b::bT 
    S::ST 

    function DifferentialEquation{aT, bT, ST}(a::aT, b::bT, S::ST) where {aT<:Fun, bT<:Fun, ST<:Space}
        new{aT, bT, ST}(a, b, S)
    end
end

DifferentialEquation(a::aT, b::bT, S::ST) where {aT<:Fun, bT<:Fun, ST<:Space} = DifferentialEquation{aT, bT, ST}(a, b, S)

struct SobolevInnerProductTerm{μT<:Fun, mT<:Bool, dT<:DifferentialEquation}
    μ::μT 
    fastmoments::mT 
    diffeq::dT 

    function SobolevInnerProductTerm{μT, mT, dT}(μ::μT, fastmoments::mT, diffeq::dT) where {μT<:Fun, mT<:Bool, dT<:DifferentialEquation} 
        new{μT, mT, dT}(μ, fastmoments, diffeq)
    end
end 

SobolevInnerProductTerm(μ::μT, fastmoments::mT, diffeq::dT) where {μT<:Fun, mT<:Bool, dT<:DifferentialEquation} = SobolevInnerProductTerm{μT, mT, dT}(μ, fastmoments, diffeq)

@inline SobolevInnerProductTerm(μ::μT) where {μT<:Fun} = SobolevInnerProductTerm(μ, false, EmptyDifferentialEquation())
@inline SobolevInnerProductTerm(μ::μT, fastmoments::mT) where {μT<:Fun, mT<:Bool} = SobolevInnerProductTerm(μ, false, EmptyDifferentialEquation())

#need to change the constructor to allow for explicitly specifying moments
struct SobolevInnerProduct{T<:SobolevInnerProductTerm, μT<:AbstractMatrix{T}, ST<:Space}
    μ::μT
    S::ST

    function SobolevInnerProduct{T, μT, ST}(μ::μT, S::ST) where {T <: SobolevInnerProductTerm, μT <: AbstractMatrix{T}, ST <: Space}
        new{T, μT, ST}(μ, S)
    end
end

SobolevInnerProduct(μ::μT, S::ST) where {T <: SobolevInnerProductTerm, μT <: AbstractMatrix{T}, ST <: Space} = SobolevInnerProduct{T, μT, ST}(μ, S)

function isclassical(fgS::SobolevInnerProduct) 
    return isclassical(fgS.S)
end

function isclassical(S::ST) where ST <: Space 
    return (ST <: ApproxFun.Jacobi) || (ST <: ApproxFun.Ultraspherical) || (ST <: ApproxFun.Laguerre) || (ST <: ApproxFun.Hermite) || (ST <: ApproxFun.Chebyshev) || (ST <: ApproxFun.Legendre)
end
#not quite ready yet - how do we do this, exactly?
# struct SobolevInnerProduct{T, μT<:AbstractMatrix{Vector{T}}} 
#     μ::μT 
#     S::Space

#     function SobolevInnerProduct{T, μT}(μ::μT, S::Space) where μT <: AbstractMatrix{Vector{T}}
#         new{T, μT}(μ, S)
#     end
# end

# SobolevInnerProduct(μ::μT, S::Space) where {T, μT <: AbstractMatrix{Vector{T}}} = SobolevInnerProduct{T, μT}(μ, S)

struct SobolevMoments{T, μT<:AbstractMatrix{Vector{T}}, ST <: Space}
    μ::μT 
    S::ST

    function SobolevMoments{T, μT, ST}(μ::μT, S::ST) where {T, μT <: AbstractMatrix{Vector{T}}, ST <: Space}
        @assert Base.size(μ, 1) == Base.size(μ, 2)
        new{T, μT, ST}(μ, S)
    end
end

SobolevMoments(μ::μT, S::ST) where {T, μT <: AbstractMatrix{Vector{T}}, ST <: Space} = SobolevMoments{T, μT, ST}(μ, S)

function SobolevInnerProduct(μ::Matrix{T}, S::Space) where T <: Fun
    terms = Matrix{SobolevInnerProductTerm}(undef, Base.size(μ, 1), Base.size(μ, 2))
    for t in 1:Base.size(μ, 1)
        for u in 1:Base.size(μ, 2)
            if Base.isassigned(μ, t, u) && Base.isstored(μ, t, u) 
                terms[t, u] = SobolevInnerProductTerm(μ[t, u])
            end 
        end
    end

    return SobolevInnerProduct(terms, S)
end

function DiagonalSobolevInnerProduct(μ::Vector{Fun}, S::Space) 
    #s = length(μ)
    terms = Vector{SobolevInnerProductTerm}(undef, length(μ))
    for i in 1:length(μ)
        terms[i] = SobolevInnerProductTerm(μ[i])
    end
    μ1 = Diagonal(terms)

    return SobolevInnerProduct(μ1, S)
end

function DiagonalSobolevInnerProduct(μ::Vector{T}, S::Space) where T <: SobolevInnerProductTerm
    return SobolevInnerProduct(Diagonal(μ), S)
end

function SobolevLegendreInnerProduct(λ::Vector{T}) where T
    S = ApproxFun.Chebyshev()
    μ = Vector{Fun}(undef, length(λ)) 
    for i in 1:length(μ) 
        μ[i] = Fun(x->λ[i], S)
    end

    return DiagonalSobolevInnerProduct(μ, S)
end

function TestSobolevInnerProduct()
    S = ApproxFun.Chebyshev() 
    μ = Vector{Fun}(undef, 3)  
    μ[1] = Fun(x->5 + 2*sin(x) + 3*cos(x)^2, S)
    μ[2] = Fun(x->((1 + 2x^6)*(1 + x^2)), S) 
    μ[3] = Fun(x->exp(x)*log(x + 3), S)

    return DiagonalSobolevInnerProduct(μ, S)
end

function TestSobolevInnerProduct(S::Space) 
    μ = Vector{Fun}(undef, 3)  
    #μ[1] = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, S)
    #μ[2] = 

    μ[1] = Fun(x->5 + 2*sin(x) + 3*cos(x)^2, S)
    μ[2] = Fun(x->((1 + 2x^6)*(1 + x^2)), S) 
    μ[3] = Fun(x->sqrt(2 + x^3), S)

    return DiagonalSobolevInnerProduct(μ, S)
end 

function TestSobolevInnerProduct2(S::Space) 
    μ = Vector{Fun}(undef, 2)  
    #μ[1] = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, S)
    #μ[2] = 

    μ[1] = Fun(x->5 + 2*sin(x) + 3*cos(x)^2, S) 
    μ[2] = Fun(x->exp(x)*log(x + 3), S)

    return DiagonalSobolevInnerProduct(μ, S)
end

function TestSobolevInnerProduct3(S::Space) 
    μ = Vector{Fun}(undef, 4)  
    #μ[1] = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, S)
    #μ[2] = 

    μ[1] = Fun(x->5 + 2*sin(x) + 3*cos(x)^2, S)
    μ[2] = Fun(x->((1 + 2x^6)*(1 + x^2)), S) 
    μ[3] = Fun(x->exp(x)*log(x + 3), S)
    μ[4] = Fun(x->sqrt(2 + x^3), S)

    return DiagonalSobolevInnerProduct(μ, S)
end

function TestNondiagonalSobolevInnerProduct(S::Space) 
    μ = Matrix{Fun}(undef, 3, 3) 

    μ[1, 1] = Fun(x->100*(5 + 2*sin(x) + 3*cos(x)^2), S)
    μ[1, 2] = Fun(x->1, S)
    μ[1, 3] = Fun(x->1, S)
    μ[2, 1] = Fun(x->1, S)
    μ[2, 2] = Fun(x->(100*((1 + 2x^6)*(1 + x^2))), S) 
    μ[2, 3] = Fun(x->1, S)
    μ[3, 1] = Fun(x->1, S)
    μ[3, 2] = Fun(x->1, S)
    μ[3, 3] = Fun(x->100*(exp(x)*log(x + 3)), S)

    return SobolevInnerProduct(μ, S)
end

function TestBandedNondiagonalSobolevInnerProduct(S::Space) 
    μ = Matrix{Fun}(undef, 3, 3) 

    μ[1, 1] = Fun(x->1 + x^2 - x^3 + x^4, S)
    μ[1, 2] = Fun(x->(1 - x^2), S)
    μ[1, 3] = Fun(x->(1 - x^2)^2, S)
    μ[2, 1] = Fun(x->(1 - x^2), S)
    μ[2, 2] = Fun(x->(3 - x^5 + 2x^6)*(1 - x^2), S) 
    μ[2, 3] = Fun(x->(1 - x^2)^2, S)
    μ[3, 1] = Fun(x->(1 - x^2)^2, S)
    μ[3, 2] = Fun(x->(1 - x^2)^2, S)
    μ[3, 3] = Fun(x->(1 + x^2 + 2x^4 + x^5)*(1 - x^2)^2, S)

    return SobolevInnerProduct(μ, S)
end

function AlgebraicFactorsInnerProduct(T::Type) 
    μ = Vector{Vector{T}}(undef, 2) 

    a = Fun(x -> (x-0.5)*(x-0.25)*(x+0.25)*(x+0.5), ApproxFun.Chebyshev())
    b = Fun(x -> 2*x*a(x) - (1-x^2)*( -0.5*(x-0.25)*(x+0.25)*(x+0.5) - 0.25*(x-0.5)*(x+0.25)*(x+0.5) + 0.25*(x-0.5)*(x-0.25)*(x+0.5) + 0.5*(x-0.5)*(x-0.25)*(x+0.25) ), ApproxFun.Chebyshev())
    S = ApproxFun.JacobiWeight(0.0, 0.5, ApproxFun.Chebyshev(-1..(-0.5)))∪ApproxFun.JacobiWeight(0.5, 0.25, ApproxFun.Chebyshev(-0.5..(-0.25)))∪ApproxFun.JacobiWeight(0.25, -0.25, ApproxFun.Chebyshev(-0.25..0.25))∪ApproxFun.JacobiWeight(-0.25, -0.5, ApproxFun.Chebyshev(0.25..0.5))∪ApproxFun.JacobiWeight(-0.5, 0.0, ApproxFun.Chebyshev(0.5..1))
    w = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, S)

    diffeq1 = DifferentialEquation(a, b, S)
    term1 = SobolevInnerProductTerm(w, true, diffeq1)

    #μ[1] = chebyshevmoments1(Float64, 2n-1, w, a, b)

    a = Fun(x -> (x-2/3)*(x-1/3)*x*(x+1/3)*(x+2/3), ApproxFun.Chebyshev())
    b = Fun(x -> 2*x*a(x) - (1-x^2)*( (-2/3)*(x-1/3)*x*(x+1/3)*(x+2/3) - (1/3)*(x-2/3)*x*(x+1/3)*(x+2/3) + (x-2/3)*(x-1/3)*(x+1/3)*(x+2/3) + (1/3)*(x-2/3)*(x-1/3)*x*(x+2/3) + (2/3)*(x-2/3)*(x-1/3)*x*(x+1/3) ), ApproxFun.Chebyshev())
    S = ApproxFun.JacobiWeight(0.0, 2/3, ApproxFun.Chebyshev(-1..(-2/3)))∪ApproxFun.JacobiWeight(2/3, 1/3, ApproxFun.Chebyshev(-2/3..(-1/3)))∪ApproxFun.JacobiWeight(1/3, 1.0, ApproxFun.Chebyshev(-1/3..0))∪ApproxFun.JacobiWeight(1.0, -1/3, ApproxFun.Chebyshev(0..1/3))∪ApproxFun.JacobiWeight(-1/3, -2/3, ApproxFun.Chebyshev(1/3..2/3))∪ApproxFun.JacobiWeight(-2/3, 0.0, ApproxFun.Chebyshev(2/3..1))
    w = Fun(x -> abs(x-2/3)^(-2/3)*abs(x-1/3)^(-1/3)*abs(x)*abs(x+1/3)^(1/3)*abs(x+2/3)^(2/3), S)

    diffeq2 = DifferentialEquation(a, b, S) 
    term2 = SobolevInnerProductTerm(w, true, diffeq2) 

    return DiagonalSobolevInnerProduct([term1, term2], ApproxFun.Chebyshev()) 
end

function AlgebraicFactorsInnerProduct(T::Type, S::ST) where ST <: Space
    μ = Vector{Vector{T}}(undef, 3) 

    a = Fun(x -> (2 - x), S)
    b = Fun(x -> 2*x*(2 - x)+ (1/2)*(1 - x^2), S)
    w = Fun(x -> 1/((2 - x)^(1/2)), S)

    diffeq1 = DifferentialEquation(a, b, S) 
    term1 = SobolevInnerProductTerm(w, true, diffeq1) 

    D = ApproxFun.Derivative(S) 
    S1 = rangespace(D)

    a = Fun(x -> (3/2 - x), S1)
    b = Fun(x -> 2*x*(3/2 - x) + (1/2)*(1 - x^2), S1)
    w = Fun(x -> 1/((3/2 - x)^(1/2)), S1)

    diffeq2 = DifferentialEquation(a, b, S1) 
    term2 = SobolevInnerProductTerm(w, true, diffeq2)

    D1 = ApproxFun.Derivative(S1) 
    S2 = rangespace(D1) 

    a = Fun(x -> (5/4 - x), S2)
    b = Fun(x -> 2*x*(5/4 - x) + (1/2)*(1 - x^2), S2)
    w = Fun(x -> 1/((5/4 - x)^(1/2)), S2)

    diffeq3 = DifferentialEquation(a, b, S2) 
    term3 = SobolevInnerProductTerm(w, true, diffeq3)


    return DiagonalSobolevInnerProduct([term1, term2, term3], S) 
end

function TestBandedSobolevInnerProduct() 
    S = ApproxFun.Legendre()
    μ = Matrix{Fun}(undef, 3, 3) 
    
    μ[1, 1] = Fun(x->100, S) 
    μ[2, 1] = Fun(x->0, S) 
    μ[1, 2] = Fun(x->0, S) 
    μ[3, 1] = Fun(x->(1 - x^2)^2, S)
    μ[2, 2] = Fun(x->100*(1 - x^2), S) 
    μ[1, 3] = Fun(x->(1 - x^2)^2, S) 
    μ[3, 2] = Fun(x->(1 - x^2)^2, S) 
    μ[2, 3] = Fun(x->(1 - x^2)^2, S)  
    μ[3, 3] = Fun(x->100*(1 - x^2)^2, S) 

    return SobolevInnerProduct(μ, S) 
end

function TestBandedSobolevInnerProduct2()
    S = ApproxFun.Legendre()
    μ = Vector{Fun}(undef, 3)
    μ[1] = Fun(x->1 + x^2 - x^3 + x^4, S)
    μ[2] = Fun(x->(3 - x^5 + 2x^6)*(1 - x^2), S)
    μ[3] = Fun(x->(1 + x^2 + 2x^4 + x^5)*(1 - x^2)^2, S)

    return DiagonalSobolevInnerProduct(μ, S)
end

function DiagonalSobolevMoments(μ::Vector{Vector{T}}, S::Space) where T 
    μ1 = Diagonal(μ)

    return SobolevMoments(μ1, S)
end

function TestSobolevMoments(T::Type, n::Int) 
    μ = Vector{Vector{T}}(undef, 2) 

    a = Fun(x -> (x-0.5)*(x-0.25)*(x+0.25)*(x+0.5), ApproxFun.Chebyshev())
    b = Fun(x -> 2*x*a(x) - (1-x^2)*( -0.5*(x-0.25)*(x+0.25)*(x+0.5) - 0.25*(x-0.5)*(x+0.25)*(x+0.5) + 0.25*(x-0.5)*(x-0.25)*(x+0.5) + 0.5*(x-0.5)*(x-0.25)*(x+0.25) ), ApproxFun.Chebyshev())
    S = ApproxFun.JacobiWeight(0.0, 0.5, ApproxFun.Chebyshev(-1..(-0.5)))∪ApproxFun.JacobiWeight(0.5, 0.25, ApproxFun.Chebyshev(-0.5..(-0.25)))∪ApproxFun.JacobiWeight(0.25, -0.25, ApproxFun.Chebyshev(-0.25..0.25))∪ApproxFun.JacobiWeight(-0.25, -0.5, ApproxFun.Chebyshev(0.25..0.5))∪ApproxFun.JacobiWeight(-0.5, 0.0, ApproxFun.Chebyshev(0.5..1))
    w = Fun(x -> abs(x-0.5)^(-0.5)*abs(x-0.25)^-0.25*abs(x+0.25)^0.25*abs(x+0.5)^0.5, S)

    μ[1] = chebyshevmoments1(Float64, 2n-1, w, a, b)

    a = Fun(x -> (x-2/3)*(x-1/3)*x*(x+1/3)*(x+2/3), ApproxFun.Chebyshev())
    b = Fun(x -> 2*x*a(x) - (1-x^2)*( (-2/3)*(x-1/3)*x*(x+1/3)*(x+2/3) - (1/3)*(x-2/3)*x*(x+1/3)*(x+2/3) + (x-2/3)*(x-1/3)*(x+1/3)*(x+2/3) + (1/3)*(x-2/3)*(x-1/3)*x*(x+2/3) + (2/3)*(x-2/3)*(x-1/3)*x*(x+1/3) ), ApproxFun.Chebyshev())
    S = ApproxFun.JacobiWeight(0.0, 2/3, ApproxFun.Chebyshev(-1..(-2/3)))∪ApproxFun.JacobiWeight(2/3, 1/3, ApproxFun.Chebyshev(-2/3..(-1/3)))∪ApproxFun.JacobiWeight(1/3, 1.0, ApproxFun.Chebyshev(-1/3..0))∪ApproxFun.JacobiWeight(1.0, -1/3, ApproxFun.Chebyshev(0..1/3))∪ApproxFun.JacobiWeight(-1/3, -2/3, ApproxFun.Chebyshev(1/3..2/3))∪ApproxFun.JacobiWeight(-2/3, 0.0, ApproxFun.Chebyshev(2/3..1))
    w = Fun(x -> abs(x-2/3)^(-2/3)*abs(x-1/3)^(-1/3)*abs(x)*abs(x+1/3)^(1/3)*abs(x+2/3)^(2/3), S)

    μ[2] = chebyshevmoments1(Float64, 2n-1, w, a, b)

    # a = Fun(x -> (x-2/3)*(x-1/3)*x*(x+1/3)*(x+2/3), ApproxFun.Chebyshev())
    # b = Fun(x -> 2*x*a(x) - (1-x^2)*( (-2/3)*(x-1/3)*x*(x+1/3)*(x+2/3) - (1/3)*(x-2/3)*x*(x+1/3)*(x+2/3) + (x-2/3)*(x-1/3)*(x+1/3)*(x+2/3) + (1/3)*(x-2/3)*(x-1/3)*x*(x+2/3) + (2/3)*(x-2/3)*(x-1/3)*x*(x+1/3) ), ApproxFun.Chebyshev())
    # S = ApproxFun.JacobiWeight(0.0, 2/3, ApproxFun.Chebyshev(-1..(-2/3)))∪ApproxFun.JacobiWeight(2/3, 1/3, ApproxFun.Chebyshev(-2/3..(-1/3)))∪ApproxFun.JacobiWeight(1/3, 1.0, ApproxFun.Chebyshev(-1/3..0))∪ApproxFun.JacobiWeight(1.0, -1/3, ApproxFun.Chebyshev(0..1/3))∪ApproxFun.JacobiWeight(-1/3, -2/3, ApproxFun.Chebyshev(1/3..2/3))∪ApproxFun.JacobiWeight(-2/3, 0.0, ApproxFun.Chebyshev(2/3..1))
    # w = Fun(x -> abs(x-2/3)^(-2/3)*abs(x-1/3)^(-1/3)*abs(x)*abs(x+1/3)^(1/3)*abs(x+2/3)^(2/3), S)

    # μ[3] = chebyshevmoments1(Float64, 2n-1, w, a, b)

    S = ApproxFun.Chebyshev()

    return DiagonalSobolevMoments(μ, S)
end

function EmptyDifferentialEquation()
    return DifferentialEquation(Fun(ApproxFun.ConstantSpace, [0.0]), Fun(ApproxFun.ConstantSpace, [0.0]), ApproxFun.ConstantSpace())
end 

function totalorder(fgS::SobolevInnerProduct) 
    return totalorder(fgS.μ)
end

function totalorder(M::MT) where MT<:AbstractMatrix
    s = 0
    for i in 1:Base.size(M, 1) 
        for j in 1:Base.size(M, 2) 
            if isassigned(M, i, j) 
               s = max(s, i + j - 2) 
            end 
        end 
    end

    return s
end

function computebandwidth(fgS::SobolevInnerProduct)
    S = fgS.S 
    #classical cases
    if S <: Jacobi 
        σ = Fun(x->1-x^2, S) 
        α = S.α 
        β = S.β 
        τ = Fun(x->β-α-(α+β+2)x, S)

        μ = fgS.μ

        for i in 0:s 
            for t in 0:i 
                u = i - t 
                ν = μ[t, u]
            end 
        end
        #do polynomial long division to find the bandwidth, using the Jacobi linearization coefficients of Hylleraas
    elseif S <: ApproxFun.Laguerre{T<:Real,D<:Ray} 
        σ = Fun(x->x, S)
        α = S.α
        τ = Fun(x->α+1-x, S)
    elseif S <: ApproxFun.Hermite{T<:Real}
        σ = Fun(x->1, S)
        τ = Fun(x->-2x, S)
    end
    #test the bandwidth condition of Proposition 5.1
    

end



# function computemoments(T::Type, fgS::SobolevInnerProduct, n::Int)
#     μ = fgS.μ 
#     s = Base.size(fgS.μ, 1)  

#     moments = Matrix{Vector{T}}(undef, s, s)

#     for t in 1:s 
#         for u in 1:s-t 
#             if isassigned(μ, t, u)
#                 moments[t, u] = threshold!([sum(chebyshevt(j)*μ[t, u]) for j in 0:2n-2], 10eps())
#             end
#         end 
#     end

#     return moments
# end
#fast moment computation for the Sobolev-Chebyshev transform
function computemoments(T::Type, fgS::SobolevInnerProduct, n::Int)
    μ = fgS.μ 
    s = totalorder(fgS)

    moments = Matrix{Vector{T}}(undef, s, s)

    if isa(fgS.μ, Diagonal)
        for i in 0:div(s, 2) 
            if μ[i + 1, i + 1].fastmoments 
                moments[i + 1, i + 1] = chebyshevmoments1(T, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
            else
                moments[i + 1, i + 1] = threshold!([sum(chebyshevt(j)*μ[i + 1, i + 1].μ) for j in 0:2n-2], 10eps())
            end
        end
    else 
        for t in 0:s
            for u in 0:s-t 
                if isassigned(μ, t + 1, u + 1) && Base.isstored(μ, t + 1, u + 1)
                    if μ[t + 1, u + 1].fastmoments 
                        moments[t + 1, u + 1] = chebyshevmoments1(T, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                    else
                        moments[t + 1, u + 1] = threshold!([sum(chebyshevt(j)*μ[t + 1, u + 1].μ) for j in 0:2n-2], 10eps())
                    end
                end
            end 
        end
    end

    return moments
end

#we want to do two things: first, make this work for other spaces and second, take the derivative each time
function computemoments2(T::Type, fgS::SobolevInnerProduct, n::Int) 
    μ = fgS.μ 
    s = totalorder(fgS)
    S = fgS.S

    moments = Matrix{Vector{T}}(undef, s, s)

    if isa(fgS.μ, Diagonal)
        moments = Vector{Vector{T}}(undef, div(s, 2) + 1)
        #moments = zeros(T, 2*n - 1, div(s, 2) + 1)
        for i in 0:div(s, 2) 
            if i == 0
                Si = S 
            else
                Di = Derivative(S, i)
                Si = rangespace(Di)
            end
            q = j->Fun(Si, [zeros(j); 1.0])
            if μ[i + 1, i + 1].fastmoments 
                moments[i + 1] = chebyshevmoments1(T, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
                # if isa(Si, Chebyshev)
                #     moments[:, i + 1] = chebyshevmoments1(T, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
                # elseif isa(Si, Jacobi) && Si.b == Si.a == 0
                #     moments[:, i + 1] = legendremoments1(T, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b) 
                # elseif isa(Si, Jacobi) 
                #     moments[:, i + 1] = jacobimoments1(T, Si, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
                # end
            else
                moments[i + 1] = threshold!([sum(q(j)*μ[i + 1, i + 1].μ) for j in 0:2n-2], 10eps())
            end
        end

        return Diagonal(moments)
    else 
        moments = Matrix{Vector{T}}(undef, s, s)
        for t in 0:s
            Dt = Derivative(S, t)
            St = rangespace(Dt)
            q = j->Fun(St, [zeros(j); 1.0])
            for u in 0:s-t 
                if isassigned(μ, t + 1, u + 1) && Base.isstored(μ, t + 1, u + 1)
                    if μ[t + 1, u + 1].fastmoments 
                        moments[:, t + 1] = chebyshevmoments1(T, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                        # if isa(Si, Chebyshev)
                        #     moments[:, t + 1] = chebyshevmoments1(T, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                        # elseif isa(St, Jacobi) && St.b == St.a == 0 
                        #     moments[:, t + 1] = legendremoments1(T, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b) 
                        # elseif isa(St, Jacobi) 
                        #     moments[:, t + 1] = jacobimoments1(T, St, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                        # end
                    else
                        moments[t + 1, u + 1] = threshold!([sum(q(j)*μ[t + 1, u + 1].μ) for j in 0:2n-2], 10eps())
                    end
                end
            end 
        end

        return moments
    end
end
#we want a banded version of computemoments2 
function bandedcomputemoments2(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int)
    μ = fgS.μ 
    s = totalorder(fgS)
    S = fgS.S

    moments = Matrix{Vector{T}}(undef, s, s)

    if isa(fgS.μ, Diagonal)
        moments = Vector{Vector{T}}(undef, div(s, 2) + 1)
        #moments = zeros(T, 2*n - 1, div(s, 2) + 1)
        for i in 0:div(s, 2) 
            Di = Derivative(S, i)
            Si = rangespace(Di)
            q = j->Fun(Si, [zeros(j); 1.0])
            if μ[i + 1, i + 1].fastmoments 
                moments[i + 1] = chebyshevmoments1(T, b + 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
                # if isa(Si, Chebyshev)
                #     moments[:, i + 1] = chebyshevmoments1(T, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
                # elseif isa(Si, Jacobi) && Si.b == Si.a == 0
                #     moments[:, i + 1] = legendremoments1(T, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b) 
                # elseif isa(Si, Jacobi) 
                #     moments[:, i + 1] = jacobimoments1(T, Si, 2n - 1, μ[i + 1, i + 1].μ, μ[i + 1, i + 1].diffeq.a, μ[i + 1, i + 1].diffeq.b)
                # end
            else
                moments[i + 1] = threshold!([sum(q(j)*μ[i + 1, i + 1].μ) for j in 0:b], 10eps())
            end
        end

        return Diagonal(moments)
    else 
        moments = Matrix{Vector{T}}(undef, s, s)
        for t in 0:s
            Dt = Derivative(S, t)
            St = rangespace(Dt)
            q = j->Fun(St, [zeros(j); 1.0])
            for u in 0:s-t 
                if isassigned(μ, t + 1, u + 1) && Base.isstored(μ, t + 1, u + 1)
                    if μ[t + 1, u + 1].fastmoments 
                        moments[:, t + 1] = chebyshevmoments1(T, b + 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                        # if isa(Si, Chebyshev)
                        #     moments[:, t + 1] = chebyshevmoments1(T, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                        # elseif isa(St, Jacobi) && St.b == St.a == 0 
                        #     moments[:, t + 1] = legendremoments1(T, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b) 
                        # elseif isa(St, Jacobi) 
                        #     moments[:, t + 1] = jacobimoments1(T, St, 2n - 1, μ[t + 1, u + 1].μ, μ[t + 1, u + 1].diffeq.a, μ[t + 1, u + 1].diffeq.b)
                        # end
                    else
                        moments[t + 1, u + 1] = threshold!([sum(q(j)*μ[t + 1, u + 1].μ) for j in 0:b], 10eps())
                    end
                end
            end 
        end

        return moments
    end
end

function semiclassicaljacobimoments(::Type{T}, N::Int, a, b, c, t) where T
    P = jacobi(b, a, ClassicalOrthogonalPolynomials.UnitInterval{T}())
    w = expand(P, x -> (t-x)^c)
    MP = ClassicalOrthogonalPolynomials.weightedgrammatrix(P)
    #p0 = P[zero(T), 1]
    wc = w.args[2].args[1]
    ν = length(wc)
    μ = PaddedVector(MP[1:ν, 1:ν]*wc, N)
    return μ
end

# function computemoments(T::Type, S::ST, n::Int) where S <: Space 

# end


#need to fix this to differentiate correctly - possibly to be more efficient too
function gramsubmatrix(fgS::SobolevInnerProduct, loi::Int, hii::Int, loj::Int, hij::Int) 
    @assert loi <= hii
    @assert loj <= hij 

    hi = max(hii, hij)

    μ = fgS.μ 
    S = fgS.S 
    s = totalorder(fgS)

    M = zeros(Float64, hii - loi + 1, hij - loj + 1)

    for t in 0:s 
        for u in 0:s-t 
            if Base.isassigned(μ, t + 1, u + 1) && Base.isstored(μ, t + 1, u + 1)
                Dt = ApproxFun.Derivative(S, t)
                if t == 0 
                    St = S 
                    Ctn = I[1:hi+1, 1:hi+1]
                    Dtn = I[1:hi+1, 1:hi+1]
                else
                    St = rangespace(Dt)
                    Ct = Conversion(S, St)
                    Ctn = Ct[1:hi+1, 1:hi+1]
                    Dtn = Dt[1:hi+1, 1:hi+1]
                end
                
                Etn = inv(Ctn)*Dtn 
               
                Du = ApproxFun.Derivative(S, u)
                if u == 0 
                    Su = S 
                    Cun = I[1:hi+1, 1:hi+1]
                    Dun = I[1:hi+1, 1:hi+1]
                else
                    Su = rangespace(Du)
                    Cu = Conversion(S, Su)
                    Cun = Cu[1:hi+1, 1:hi+1]
                    Dun = Du[1:hi+1, 1:hi+1]
                end
                Eun = inv(Cun)*Dun

                for i in loi:hii 
                    for j in loj:hij 

                        q = Fun(S, Etn[:, i + 1])
                        r = Fun(S, Eun[:, j + 1])
                
                        M[i - loi + 1, j - loj + 1] = M[i - loi + 1, j - loj + 1] + threshold!(sum(q*μ[t + 1, u + 1].μ*r), 100eps())
                        #M = M + threshold!([sum(q(a)*μ[t, u]*r(b)) for a in loi:hii, b in loj:hij], 100eps())
                    end 
                end
            end
        end 
    end

    return M
end

function bandedgramsubmatrix(fgS::fgST, loi::Int, hii::Int, loj::Int, hij::Int, b::Int) where fgST <: SobolevInnerProduct
    @assert loi <= hii
    @assert loj <= hij 

    hi = max(hii, hij)

    μ = fgS.μ 
    S = fgS.S 
    s = totalorder(fgS)

    #expansions = Diagonal(ones(T, hi + 1))

    #p = j->Fun(S, [zeros(j); 1.0])
    #Dt = ApproxFun.Derivative(S, t)
    #Dn = D[1:hi, 1:hi]

    M = zeros(Float64, hii - loi + 1, hij - loj + 1)

    SS = S

    for i in 0:s 

    end

    for t in 0:s 
        for u in 0:s-t 
            #q = p 
            #r = p
            

            # for a in loi:hii 
            #     q(a) = D1*p(a)
            # end 

            # for b in loi:hii 
            #     r(b) = D2*p(b)
            # end

            #q = Fun(S, D1*coefficients(p)) 
            #r = Fun(S, D2*coefficients(p))
            
            if Base.isassigned(μ, t + 1, u + 1) && Base.isstored(μ, t + 1, u + 1)
                Dt = ApproxFun.Derivative(S, t)
                if t == 0 
                    St = S 
                    Ct = Conversion(S, St)
                    Ctn = I[1:hi+1, 1:hi+1] 
                    Dtn = I[1:hi+1, 1:hi+1] 
                else 
                    St = rangespace(Dt)
                    Ct = Conversion(S, St)
                    Ctn = Ct[1:hi+1, 1:hi+1]
                    Dtn = Dt[1:hi+1, 1:hi+1]
                end
                
                Etn = inv(Ctn)*Dtn 
                # for i in 1:t 
                #     q = q'
                # end 
                # for j in 1:u 
                #     r = r' 
                # end
                Du = ApproxFun.Derivative(S, u)
                if u == 0 
                    Su = S 
                    Cu = Conversion(S, Su)
                    Cun = I[1:hi+1, 1:hi+1] 
                    Dun = I[1:hi+1, 1:hi+1] 
                else 
                    Su = rangespace(Du)
                    Cu = Conversion(S, Su)
                    Cun = Cu[1:hi+1, 1:hi+1]
                    Dun = Du[1:hi+1, 1:hi+1]
                end
                Eun = inv(Cun)*Dun

                for i in loi:hii 
                    for j in max(loj, i - b):min(hij, i + b) 

                        q = Fun(S, Etn[:, i + 1])
                        r = Fun(S, Eun[:, j + 1])
                
                        M[i - loi + 1, j - loj + 1] = M[i - loi + 1, j - loj + 1] + threshold!(sum(q*μ[t + 1, u + 1].μ*r), 100eps())
                        #M = M + threshold!([sum(q(a)*μ[t, u]*r(b)) for a in loi:hii, b in loj:hij], 100eps())
                    end 
                end
            end
        end 
    end

    return M
end

function DenseGramMatrix(T::Type, fgS::fgST, n::Int) where fgST <: SobolevInnerProduct
    return gramsubmatrix(fgS, 0, n - 1, 0, n - 1)
end

function BandedGramMatrix(T::Type, fgS::fgST, n::Int, b::Int) where fgST <: SobolevInnerProduct 
    return bandedgramsubmatrix(fgS, 0, n - 1, 0, n - 1, b)
end
#we need a better way of getting a dense Gram matrix without this insanity


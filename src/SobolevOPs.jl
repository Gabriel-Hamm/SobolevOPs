__precompile__()
module SobolevOPs
    # using LinearAlgebra

    # import Base: convert, view, size
    # import Base: copy, getindex, setindex!, show, one, zero, inv, isless
    # import Base: div, rem
    # import Base: broadcast, Matrix, promote_op
    # import Base: +, -, *, /, \, ==, !=
    # import LinearAlgebra: Factorization, rank, norm, cond, istriu, istril, issymmetric, ishermitian,
    #                                transpose, adjoint
    # import LinearAlgebra.BLAS: @blasfunc, libblas, BlasInt, BlasFloat, BlasReal, BlasComplex
    #SobolevInnerProduct exports
    export DifferentialEquation, SobolevInnerProductTerm, SobolevInnerProduct, SobolevMoments 
    export DiagonalSobolevInnerProduct, SobolevLegendreInnerProduct
    export TestSobolevInnerProduct, TestSobolevInnerProduct2, TestSobolevInnerProduct3
    export AlgebraicFactorsInnerProduct
    export TestBandedSobolevInnerProduct, TestBandedSobolevInnerProduct2 
    export EmptyDifferentialEquation
    export totalorder 
    export computemoments 
    export DenseGramMatrix, BandedGramMatrix, gramsubmatrix, bandedgramsubmatrix
    #SobolevGramMatrix exports 
    export SobolevGramMatrix, BandedSobolevGramMatrix
    export compute_skew_generators, cholesky 
    export sobolevtransform, bandedsobolevtransform 
    export gautschi, modifiedchebyshevalgorithm
    #structured exports  
    #sobolevchebyshev exports 
    export hsobolevchebyshev, qsobolevchebyshev, densew, fastdensew, chebyshevmoments1, meanrank, plothmat
    #sobolevhierarchicalapprox 
    export HierarchicalMatrix, SobolevHierarchicalMatrix, hierarchicalapprox, sobolevhierarchicalapprox
    #sobolevlowrankupdate exports 
    export sobolevlowrankupdate, lowrankevaluate
    #plotting exports 
    export sobolevtransformerror, bandedsobolevtransformerror, sobolevchebysheverror 
    export sobolevlowrankupdateerror, bandedsobolevlowrankupdateerror, sobolevchebyshevlowrankupdateerror


    # export compute_skew_generators, cholesky
    # export hodlrtriangularinverse, hodlrdiagonalplusrankr, sobolevlowrankupdate
    # export hsobolevchebyshev, qsobolevchebyshev
    # #export LowRankMatrix, BarycentricMatrix2D, EvenBarycentricMatrix
    # #export @hierarchical, barycentricmatrix, blocksize, blockgetindex
    # #export add_col, add_col!, lrzeros, indsplit

    # mul!(args...) = LinearAlgebra.mul!(args...)

    include("SobolevInnerProduct.jl")
    include("SobolevGramMatrix.jl")
    include("structured.jl")
    include("sobolevchebyshev.jl")
    include("sobolevhierarchicalapprox.jl")
    include("sobolevlowrankupdate.jl")
    include("plotting.jl")

end # module
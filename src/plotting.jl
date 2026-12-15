#direct Cholesky and hierarchical plots are done now 
#banded plots need one more bug to get fixed
#low-rank update plots can happen tomorrow
using LinearAlgebra, BandedMatrices, Plots, PyPlot 

function sobolevgrammatrixerror(T::Type, fgS::SobolevInnerProduct, n::Int; classical=false, diag=false, auto=true)
    @time W = SobolevGramMatrix(T, fgS, n; classical, diag, auto)
    WD = DenseGramMatrix(T, fgS, n)

    return norm(W.W - WD)/norm(WD)
end

function sobolevgrammatrixerror(moments::Matrix{Vector{T}}, S::ST, n::Int; classical=false, diag=false, auto=true) where {T, ST <: Space}
    @time W = SobolevGramMatrix(moments, S, n; classical, diag, auto)
    
end

function sobolevtransformerror(T::Type, fgS::SobolevInnerProduct, n::Int; classical=false, diag=false, auto=true)
    @time R = sobolevtransform(T, fgS, n; classical, diag, auto)
    WD = DenseGramMatrix(T, fgS, n)
    RD = cholesky(Symmetric(WD)).U 
    v = rand(T, n)

    return [norm(R*v - RD*v, 2)/norm(R*v, 2), norm(R*v - RD*v, Inf)/norm(R*v, Inf)]
end

function bandedsobolevtransformerror(T::Type, fgS::SobolevInnerProduct, n::Int, b::Int; classical=false, diag=false, auto=true)
    @time R = bandedsobolevtransform(T, fgS, n, b; classical, diag, auto)
    WB = BandedGramMatrix(T, fgS, n, b)

    #display(WB) 
    RB = cholesky(Symmetric(WB)).U 

    #display(RB)
    v = rand(T, n)

    return [norm(R*v - RB*v, 2)/norm(R*v, 2), norm(R*v - RB*v, Inf)/norm(R*v, Inf)]
end

function sobolevhierarchicalapproxerror(T::Type, fgS::SobolevInnerProduct, n::Int) 
    @time W, R = sobolevhierarchicalapprox(T, fgS, n)
    WS = SobolevGramMatrix(T, fgS, n) 
    RS = cholesky(WS.W).U
    #WD = DenseGramMatrix(T, fgS, n)
    #RD = cholesky(WD).U

    v = rand(T, n)

    return [norm(hmatvec(R, v) - RS*v, 2)/norm(RS*v, 2), norm(hmatvec(R, v) - RS*v, Inf)/norm(RS*v, Inf)]
end

function hierarchicalapproxerror(T::Type, fgS::SobolevInnerProduct, n::Int)
    @time W, R = hierarchicalapprox(T, fgS, n)
    WS = SobolevGramMatrix(T, fgS, n) 
    RS = cholesky(WS.W).U
    #WD = DenseGramMatrix(T, fgS, n)
    #RD = cholesky(WD).U

    v = rand(T, n)
    #hmatvec is broken somehow... what?

    return [norm(hmatvec(R, v) - RS*v, 2)/norm(RS*v, 2), norm(hmatvec(R, v) - RS*v, Inf)/norm(RS*v, Inf)]
end

function sobolevchebysheverror(T::Type, fgS::SobolevInnerProduct, n::Int)
    @time W, R = qsobolevchebyshev(T, fgS, n)
    WD, RD = fastdensew(T, fgS, n)
    v = rand(T, n)

    return [norm(hmatvec(R, v) - RD*v, 2)/norm(RD*v, 2), norm(hmatvec(R, v) - RD*v, Inf)/norm(RD*v, Inf)]
end

function sobolevlowrankupdateerror(fgS::SobolevInnerProduct, n::Int, M::Vector{Vector{T}}) where T
    @time R = sobolevtransform(T, fgS, n) 
    U = lowrankevaluate(fgS, n, M)
    @time R1 = sobolevlowrankupdate(fgS, R, M)

    R2 = cholesky(Symmetric(R'*R + U*U')).U

    #display(R1'*R1 - R2'*R2)

    #display(R1 ./ R2)

    v = rand(T, n)

    return [norm(R1*v - R2*v, 2)/norm(R2*v, 2), norm(R1*v - R2*v, Inf)/norm(R2*v, Inf)]
end
#what is happening here? why is it the dense Cholesky that fails? R'R + UU' should always be SPD
function bandedsobolevlowrankupdateerror(fgS::SobolevInnerProduct, n::Int, b::Int, M::Vector{Vector{T}}) where T 
    @time R = bandedsobolevtransform(T, fgS, n, b) 
    #display(R)
    U = lowrankevaluate(fgS, n, M)
    #display(U)
    @time R1 = sobolevlowrankupdate(fgS, R, M)
    #display(R1)
    #display(eigen(R1))

    #println("Matrices:")

    #display(typeof(R1))

    #display(R'*R + U*U')
    #display(R1'*R1)
    #display((R'*R + U*U' - R1'*R1) ./(R1'*R1))
    #println("Eigenvalues:")
    #display(eigen(Symmetric(R'*R + U*U')))
    #display(eigen(Symmetric(R'*R)))

    C = cholesky(Symmetric(R'*R + U*U'))

    R2 = C.U

    #display(R2'*R2)

    #display(R1)
    #display(R2)
    #display(R1 - R2)

    v = rand(T, n)

    return [norm(R1*v - R2*v, 2)/norm(R2*v, 2), norm(R1*v - R2*v, Inf)/norm(R2*v, Inf)]
end
#R1 is close to RD here, so clearly something is wrong with the way R2 is being defined... but what?
#either way, we can finally do these plots tomorrow
function sobolevchebyshevlowrankupdateerror(fgS::SobolevInnerProduct, n::Int, M::Vector{Vector{T}}) where T 
    W, R = hsobolevchebyshev(T, fgS, n) 
    U = fastlowrankevaluate(fgS, n, M)
    U1 = lowrankevaluate(fgS, n, M)
    #display(U)
    #display(U1)
    println("Starting low rank update")
    #sobolevlowrankupdatetest(R, U)
    @time R1 = sobolevlowrankupdate(fgS, R, M) 

    #display(R1.A)

    #U1 = lowrankevaluate(fgS, n, M)

    #W2 = hadd(W, HierarchicalMatrices.LowRankMatrix(U1, Diagonal(ones(T, Base.size(U1, 2))), U1))
    #R2 = sobolevhierarchicalcholesky(W2)
    #R2D = cholesky(Symmetric(Matrix(W2.A))).U
    # println("Approximation error:")
    # display(norm(Matrix(R2.A)'*Matrix(R2.A) + U1*U1' - R2D'*R2D)/norm(Matrix(W2.A)))
    # display(norm(Matrix(W.A) + U1*U1' - Matrix(W2.A))/norm(Matrix(W2.A)))
    # display(norm(Matrix(R2.A) - R2D)/norm(Matrix(R2.A)))

    #display(W2.A)
    #display(R2.A)

    #display(norm(Matrix(R1.A) - Matrix(R2.A))/norm(Matrix(R2.A)))

    #WD = Matrix(W.A) + U1*U1' 

    #display(WD)

    #display(norm(Matrix(W2.A) - WD)/norm(WD))

    #RD = cholesky(Symmetric(WD)).U 

    #display(WD)
    #display(RD)

    #v = rand(T, n) 

    #display(norm(Matrix(R1.A)'*Matrix(R1.A) - WD)/norm(WD))

    #display(norm(Matrix(R1.A)*v - Matrix(R2.A)*v, 2)/norm(Matrix(R2.A)*v, 2))
    # display(norm(RD*v, 2))
    # display(norm(hmatvec(R2, v), 2))
    # println("Check3")
    # display(norm(hmatvec(R1, v) - RD*v, 2)/norm(RD*v, 2))
    # display(norm(hmatvec(R1, v) - hmatvec(R2, v), 2)/norm(RD*v, 2))
    # display(norm(hmatvec(R1, v) - RD*v, 2))
    # display(norm(hmatvec(R2, v) - RD*v, 2))
    # display(norm(Matrix(R2.A) - RD)/norm(RD))

    #return [norm(hmatvec(R1, v) - RD*v, 2)/norm(RD*v, 2), norm(hmatvec(R1, v) - RD*v, Inf)/norm(RD*v, Inf)]
    return 0
end
#Section 2.4.2 recurrence time and error plots
# trend1 = nn -> nn^2 
# nn = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
# err = [3.980739058736799e-15, 2.5647782546954604e-15, 4.967345420420848e-15, 6.380771028467699e-15, 1.0087968827663859e-14, 1.3503548655163212e-14, 1.4077252121259234e-14, 1.817757153022167e-14, 2.1781387257021216e-14, 2.6903156285180482e-14]
# err2 = [5.108107305589833e-15, 3.2872547962253497e-15, 6.007745351184769e-15, 5.418565264181662e-15, 1.2109474978062682e-14, 1.0994281428548403e-14, 1.3635360503761775e-14, 1.843595344548703e-14, 2.1032636011671177e-14, 2.3414472902454106e-14]


# PyPlot.figure(1)
# PyPlot.clf()
# #PyPlot.marker("o")
# PyPlot.loglog(nn, err2, marker="o")
# PyPlot.loglog(nn, trend1.(nn).*(err2[end]/trend1(nn[end])), "k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("\$\\frac{||We_n - W_P^{(s)}e_n||_2}{||(W_P^{(s)})e_n||_2}\$")
# PyPlot.legend(["Sobolev-Gram recurrence","\$\\mathcal{O}(n^2)\$"])
# PyPlot.grid(true)
# PyPlot.savefig("stablediagonalrecurrenceerror2.png", bbox_inches="tight")
# trend2 = nnn -> nnn^2
# nnn = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400, 420, 440, 460, 480, 500]
# tt = [0.012268, 0.040240, 0.064079, 0.100798, 0.140035, 0.192561, 0.258384, 0.359849, 0.480136, 0.596847, 0.727150, 0.861304, 1.003915, 1.179920, 1.362002, 1.562872, 1.803099, 2.006782, 2.215330, 2.524213, 2.727839, 2.981796, 3.297025, 3.570941, 3.892666]

# PyPlot.figure(1)
# PyPlot.clf()
# #PyPlot.marker("o")
# PyPlot.loglog(nnn, tt, marker="o")
# PyPlot.loglog(nnn, trend1.(nnn).*(tt[end]/trend1(nnn[end])), "k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("Execution Time (sec)")
# PyPlot.legend(["Sobolev-Gram recurrence","\$\\mathcal{O}(sn^2)\$"])
# PyPlot.grid(true)
# PyPlot.savefig("stablediagonalrecurrencetime.png", bbox_inches="tight")

#Sobolev-Gram matrix recurrence plots 

#higher-order recurrence of section 2.4.1 
sgn1 = [20, 40, 60, 80, 100, 120, 140]
sgnt = [0.001004, 0.001339, 0.001083, 0.001151, 0.001570]
sgnerr2 = [1.1943173220277721e-11, 9.714693634844793e-10, 6.64214377310643e-9, 6.062634336724957e-8, 1.6513884051672812e-7]
sgnerrinf = [3.170678444712281e-11, 2.401691849094375e-9, 1.4802140940745151e-8, 1.201020858571543e-7, 2.9238693324926245e-7]
#for Legendre TestSobolevInnerProduct() (because it's faster)
sgn1 = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500]
sgnt = [0.001152, 0.001535, 0.005059] 
sgnerr2 = [2.6812906455030807e-11, 1.8165569587008718e-9, 1.3988312396163708e-9] 
sgnerrinf = [2.8378158726903956e-11, 2.672760130760937e-9, 2.7754288531287245e-9]
#for real this time

sgn1 = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 450, 500]
sgn12 = [20, 40, 60, 80, 100, 120, 140]
sgn1t = [0.001295, 0.000951, 0.001009, 0.001000, 0.001904, 0.002679, 0.003930, 0.004228, 0.004204, 0.004429, 0.007041, 0.011055, 0.015098, 0.018168, 0.025726, 0.028092]
sgn1mem = [71.854*2^10, 269.204*2^10, 597.624*2^10, 1.033*2^20, 1.611*2^20, 2.316*2^20, 3.150*2^20, 4.112*2^20, 5.203*2^20, 6.421*2^20, 10.028*2^20, 14.436*2^20, 19.645*2^20, 25.655*2^20, 32.466*2^20, 40.078*2^20]
#Frobenius norm relative error 
sgn1err = [7.290842134754819e-12, 8.661274236021205e-11, 2.2094217538127788e-10, 2.3328478024174994e-9, 1.2640617965294497e-8, 4.420023069197823e-8, 1.4015752489312882e-7]
#five-term recurrence of section 2.4.2 
sgn2 = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 450, 500]
sgn22 = [20, 40, 60, 80, 100, 120, 140]
sgn2t = [0.000188, 0.000374, 0.000579, 0.000835, 0.001462, 0.001742, 0.003024, 0.004398, 0.005855, 0.007658, 0.013738, 0.021842, 0.030258, 0.039481, 0.048871, 0.058374] 
sgn2mem = [225.153*2^10, 842.957*2^10, 1.816*2^20, 3.129*2^20, 4.974*2^20, 6.996*2^20, 9.484*2^20, 12.448*2^20, 15.597*2^20, 19.161*2^20, 29.863*2^20, 43.287*2^20, 58.673*2^20, 76.390*2^20, 96.992*2^20, 119.442*2^20]
sgn2err = [3.909466058711415e-15, 4.955396253398361e-15, 1.3689989215251979e-14, 1.2341072330860256e-14, 2.966970334134608e-14, 3.57936181983396e-14, 4.319520531376115e-14]
#for nondiagonal inner product 
sgn3 = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 450, 500]
sgn32 = [20, 40, 60, 80, 100, 120]
#redo this - too much gc time from the interface
#sgn3t = [0.000504, 0.000757, 0.001320, 0.002024, 0.003140, 0.005455, 0.007925, 0.011542, 0.018314, 0.020995, 0.028447, 0.049434, 0.065443, 0.089011, ]
sgn3t = [0.000364, 0.000757, 0.001299, 0.002080, 0.003346, 0.006234, 0.009368, 0.010665, 0.013632, 0.018888, 0.030794, 0.043838, 0.060699, 0.093431, 0.115334, 0.128950]
sgn3mem = [506.005*2^10, 1.784*2^20, 3.885*2^20, 6.674*2^20, 10.536*2^20, 14.825*2^20, 20.067*2^20, 26.279*2^20, 32.935*2^20, 40.449*2^20, 62.957*2^20, 91.063*2^20, 123.406*2^20, 160.645*2^20, 203.782*2^20, 250.939*2^20]
sgn3err = [4.180506650517539e-15, 5.494858331699281e-15, 1.244091011984885e-14, 1.1071603978589572e-14, 2.765197871085408e-14, 3.972098904753611e-14]
trendsg = sgn1 -> sgn1^2
trendsgn1err = sgn1 -> sgn1^6
trendsgn2err = sgn2 -> sgn2^2
#Sobolev-Gram matrix recurrence plots 
PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(sgn1, sgn1t, marker=".", color="k", linestyle=" ")
PyPlot.loglog(sgn2, sgn2t, marker="x", color="k", linestyle=" ")
PyPlot.loglog(sgn1, trendsg.(sgn1).*(sgn1t[end]/trendsg(sgn1[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Higher-order recurrence","Five-term recurrence", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevgrammatrixtime.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(sgn1, sgn1mem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(sgn2, sgn2mem, marker="x", color="k", linestyle=" ")
PyPlot.loglog(sgn1, trendsg.(sgn1).*(sgn1mem[end]/trendsg(sgn1[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory usage (bytes)")
PyPlot.legend(["Higher-order recurrence","Five-term recurrence", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevgrammatrixmem.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(sgn12, sgn1err, marker=".", color="k", linestyle=" ")
PyPlot.loglog(sgn22, sgn2err, marker="x", color="k", linestyle=" ")
PyPlot.loglog(sgn12, trendsgn1err.(sgn12).*(sgn1err[end]/trendsgn1err(sgn12[end])), "k")
PyPlot.loglog(sgn22, trendsgn2err.(sgn22).*(sgn2err[end]/trendsgn2err(sgn22[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["Higher-order recurrence","Five-term recurrence", "\$\\mathcal{O}(n^6)\$", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevgrammatrixerror.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(sgn3, sgn3t, marker=".", color="k", linestyle=" ")
PyPlot.loglog(sgn3, trendsg.(sgn3).*(sgn3t[end]/trendsg(sgn3[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Five-term recurrence", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("nondiagonalsobolevgrammatrixtime.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(sgn3, sgn3mem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(sgn3, trendsg.(sgn3).*(sgn3mem[end]/trendsg(sgn3[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage (bytes)")
PyPlot.legend(["Five-term recurrence", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("nondiagonalsobolevgrammatrixmem.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(sgn32, sgn3err, marker=".", color="k", linestyle=" ")
PyPlot.loglog(sgn32, trendsg.(sgn32).*(sgn3err[end]/trendsgn2err(sgn32[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["Five-term recurrence", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("nondiagonalsobolevgrammatrixerror.png", bbox_inches="tight")

#general Sobolev transform time, memory, error plots 
#diagonal recurrence and TestSobolevInnerProduct(Legendre()) are used here
genn = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400, 420, 440, 460, 480, 500] 
genn2 = [20, 40, 60, 80, 100, 120, 140]
#n = 400
#time/mem with moment computation
gent = [0.010440, 0.031504, 0.057794, 0.090046, 0.131113, 0.176271, 0.233292, 0.297740, 0.373323, 0.446790, 0.528784, 0.623801, 0.736830, 0.884734, 0.992522, 1.119841, 1.278247, 1.450466, 1.614300, 1.797526, 2.036697, 2.214368, 2.430284, 2.942254, 2.890721]
genmem = [3.116*2^20, 10.238*2^20, 21.075*2^20, 35.619*2^20, 53.882*2^20, 75.868*2^20, 101.535*2^20, 130.912*2^20, 163.994*2^20, 200.780*2^20, 241.270*2^20, 285.467*2^20, 333.372*2^20, 384.981*2^20, 440.289*2^20, 499.315*2^20, 562.040*2^20, 628.461*2^20, 698.595*2^20, 772.434*2^20, 849.976*2^20, 931.219*2^20, 1016.174*2^20, 1.079*2^30, 1.169*2^30]
#time/mem without moment computation 
gentfast = [0.000187, 0.000352, 0.000969, 0.000502, 0.001014, 0.000975, 0.001981, 0.002740, 0.003951, 0.005706, 0.007993, 0.007415, 0.011993, 0.010573, 0.015156, 0.016377, 0.016567, 0.020310, 0.022931, 0.022430, 0.028641, 0.031450, 0.036990, 0.036559, 0.039395]

#error
generr2 = [2.8861645641764155e-14, 4.626712003811701e-13, 1.8074064592487434e-12, 9.345756910173116e-12, 2.647645787514209e-11, 4.18482097652084e-11, 9.146896556403936e-11]
generrinf = [6.541940653537697e-14, 9.713762356553645e-13, 4.773008687237187e-12, 2.4060570454612004e-11, 5.1380077320890114e-11, 1.0043080596073517e-10, 2.185557948923272e-10]

#with s = 2 inner product 
genns2 = [20, 30, 40, 50, 60, 70, 80, 90, 100]
generrs22 = [3.08667644122476e-15, 1.2136950690224293e-14, 1.8580769472333937e-14, 3.8956830521425694e-14, 5.600068995025529e-14, 6.59756188818805e-14, 1.0816528830435401e-13, 1.7056002103251626e-13, 1.8710713347327512e-13]
generrs2inf = [5.280823013923395e-15, 2.093234371451583e-14, 3.947261125683679e-14, 9.66083237901083e-14, 1.443534938676846e-13, 1.5557930956177675e-13, 2.667417437251562e-13, 4.410856399872436e-13, 5.25587768608373e-13]

trend2s2 = genns2 -> genns2^2

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(genns2, generrs22, marker=".", color="k", linestyle=" ")
PyPlot.loglog(genns2, generrs2inf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(genns2, trend2s2.(genns2).*(generrs22[end]/trend2s2(genns2[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm","\$\\infty\$-norm", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevtransformerror (s = 2).png", bbox_inches="tight")

#with s = 6 inner product
genns6 = [20, 30, 40, 50, 60, 70, 80]
generrs62 = [3.8518103508324875e-14, 3.957927319064095e-13,  2.0947890663046435e-12, 1.0666850643277119e-11, 2.739662001604658e-11,  6.746107979014305e-11, 1.5573863654875946e-10]
generrs6inf = [5.0941662954060836e-14, 6.674729264245528e-13, 4.289069971565679e-12, 2.183552399724943e-11, 5.090475298128538e-11, 1.177934413617672e-10, 3.970353952297256e-10]

trend2s6 = genns6 -> genns6^6

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(genns6, generrs62, marker=".", color="k", linestyle=" ")
PyPlot.loglog(genns6, generrs6inf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(genns6, trend2s6.(genns6).*(generrs62[end]/trend2s6(genns6[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm","\$\\infty\$-norm", "\$\\mathcal{O}(n^6)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevtransformerror (s = 6).png", bbox_inches="tight")

trendn = genn -> genn^3

trendmem = genn -> genn^2

trend4 = genn2 -> genn2^4


PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(genn, gent, marker=".", color="k", linestyle=" ")
PyPlot.loglog(genn, trendn.(genn).*(gent[end]/trendn(genn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Sobolev transform","\$\\mathcal{O}(n^3)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevtransformtime.png", bbox_inches="tight")



PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(genn, genmem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(genn, trendmem.(genn).*(genmem[end]/trendmem(genn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage (bytes)")
PyPlot.legend(["Sobolev transform","\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevtransformmem.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(genn2, generr2, marker=".", color="k", linestyle=" ")
PyPlot.loglog(genn2, generrinf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(genn2, trend4.(genn2).*(generr2[end]/trend4(genn2[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm","\$\\infty\$-norm", "\$\\mathcal{O}(n^4)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevtransformerror.png", bbox_inches="tight")

#Gautschi algorithm time, mem, error plots 
#not including moment computation
gautschin = [20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400, 420, 440, 460, 480, 500] 
gautschit = [0.000200, 0.000735, 0.002112, 0.004748, 0.008455, 0.015724, 0.021298, 0.034352, 0.049512, 0.069139, 0.093006, 0.125339, 0.165932, 0.218518, 0.278681, 0.338174, 0.408028, 0.487364, 0.569556, 0.715415, 0.784600, 0.955312, 1.050114, 1.191975, 1.343949]

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(genn, gentfast, marker=".", color="k", linestyle=" ")
PyPlot.loglog(genn, gautschit, marker="x", color="k", linestyle=" ")
PyPlot.loglog(genn, trendn.(genn).*(gentfast[end]/trendn(genn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Sobolev transform", "Gautschi & Zhang (1995)","\$\\mathcal{O}(n^3)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevtransformtimegautschi.png", bbox_inches="tight")

#banded time, mem, error plots

bn = [100, 200, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000]
bn2 = [50, 100, 150, 200, 250]
bt = [0.000758, 0.001036, 0.001502, 0.004415, 0.003832, 0.004452, 0.005130, 0.006278, 0.009022, 0.011714, 0.015734, 0.024405, 0.034242, 0.033794, 0.041144, 0.050374, 0.051575, 0.057172]
bmem = [489.925*2^10, 837.113*2^10, 1.837*2^20, 3.534*2^20, 5.232*2^20, 6.929*2^20, 8.627*2^20, 10.324*2^20, 13.719*2^20, 17.114*2^20, 20.509*2^20, 27.299*2^20, 34.090*2^20, 40.879*2^20, 47.669*2^20, 54.460*2^20, 61.250*2^20, 68.040*2^20]
berr2 = [1.6683899366314099e-13, 1.634348790040357e-12, 6.67723339573551e-12, 1.466384691526322e-11, 2.4727862767169142e-11]
berrinf = [2.92675248869416e-13, 2.3587083087837958e-12, 9.129939753824981e-12, 2.224651364841959e-11, 4.3808882283505475e-11]

trendbn = bn -> bn

trendberr = bn2 -> bn2^3

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(bn, bt, marker=".", color="k", linestyle=" ")
PyPlot.loglog(bn, trendbn.(bn).*(bt[end]/trendbn(bn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Banded Sobolev transform","\$\\mathcal{O}(b^2n)\$"])
PyPlot.grid(true)
PyPlot.savefig("bandedsobolevtransformtime.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(bn, bmem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(bn, trendbn.(bn).*(bmem[end]/trendbn(bn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage (bytes)")
PyPlot.legend(["Banded Sobolev transform","\$\\mathcal{O}(b^2n)\$"])
PyPlot.grid(true)
PyPlot.savefig("bandedsobolevtransformmem.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(bn2, berr2, marker=".", color="k", linestyle=" ")
PyPlot.loglog(bn2, berrinf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(bn2, trendberr.(bn2).*(berr2[end]/trendberr(bn2[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm","\$\\infty\$-norm", "\$\\mathcal{O}(n^3)\$"])
PyPlot.grid(true)
PyPlot.savefig("bandedsobolevtransformerror.png", bbox_inches="tight")

#hsobolevchebyshev and qsobolevchebyshev rank plots

# n = 260 
# 64.0
# 21.0
# 23.0

# n = 516 
#  64.0
#  20.25
#  23.0
#  24.0

# n = 1028
#  64.0
#  19.625
#  22.75
#  24.0
#  26.0

#  n = 2052
#  64.0
#  18.8125
#  22.0
#  24.0
#  26.0
#  28.0

# n = 4100 
# 64.0
#  18.0
#  21.0
#  23.25
#  25.75
#  28.0
#  29.0

#n = 8196
#64.0
#  17.015625
#  20.0
#  22.4375
#  24.875
#  27.25
#  28.5
#  30.0

#hsobolevchebyshev time and memory plots 
n = [258, 514, 1026, 2050, 4098, 8194, 16386, 32770]
n2 = [258, 514, 1026, 2050, 4098, 8194]
ht = [0.044502, 0.381487, 1.376336, 4.445146, 12.613829, 32.688162, 87.336934, 250.94935]
qt = [0.071673, 0.394133, 1.410767, 4.473659, 14.546019, 32.776137, 89.886614, 250.736319]
hmem = [32.811*2^20, 160.440*2^20, 567.745*2^20, 1.751*2^30, 4.972*2^30, 13.355*2^30, 34.679*2^30, 88.777*2^30] 
qmem = [66.608*2^20, 246.607*2^20, 776.820*2^20, 2.219*2^30, 5.974*2^30, 15.319*2^30, 37.871*2^30, 91.319*2^30]
herr2 = [7.595042813111863e-14, 2.359617875100781e-11, 6.351732656655358e-11, 2.7361315248244405e-10, 9.631229146037616e-10, 7.104397153294275e-9]
herrinf = [2.6189258283188996e-13, 6.619639766590884e-11, 2.220299800886765e-10, 7.379229902207584e-10, 3.461153343324197e-9, 3.489628321607082e-8]
qerr2 = [2.637734792614487e-13, 1.2471941674077848e-11, 6.166565208649484e-11, 2.5584481721751024e-10, 9.967857879410404e-10, 8.6744949739217e-9]
qerrinf = [1.607990995058346e-12, 4.1298332600517423e-11, 2.3577904978396084e-10, 9.404861988917765e-10, 3.956078042172096e-9, 2.661783380025353e-8]

trendhsc = n -> n*log2(n)^4
trendherr = n2 -> n2^2

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(n, ht, marker=".", color="k", linestyle=" ")
PyPlot.loglog(n, qt, marker="x", color="k", linestyle=" ")
PyPlot.loglog(n, trendhsc.(n).*(ht[end]/trendhsc(n[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Hierarchical","Quasiseparable", "\$\\mathcal{O}(n\\log^4{n})\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevchebyshevtime.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(n, hmem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(n, qmem, marker="x", color="k", linestyle=" ")
PyPlot.loglog(n, trendhsc.(n).*(hmem[end]/trendhsc(n[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage (bytes)")
PyPlot.legend(["Hierarchical","Quasiseparable", "\$\\mathcal{O}(n\\log^4{n})\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevchebyshevmem.png", bbox_inches="tight")

#qsobolevchebyshev time and memory plots 
# n = [258, 514, 1026, 2050, 4098, 8194, 16386, 32770] 
# t = [0.071673, 0.394133, 1.410767, 4.473659, 14.546019, 32.776137, 89.886614, 250.736319]
# mem = [66.608*2^20, 246.607*2^20, 776.820*2^20, 2.219*2^30, 5.974*2^30, 15.319*2^30, 37.871*2^30, 91.319*2^30]

#hsobolevchebyshev error plots 
PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(n2, herr2, marker=".", color="k", linestyle=" ")
PyPlot.loglog(n2, herrinf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(n2, qerr2, marker="+", color="k", linestyle=" ")
PyPlot.loglog(n2, qerrinf, marker="o", color="k", linestyle=" ")
PyPlot.loglog(n2, trendherr.(n2).*(herr2[end]/trendherr(n2[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["Hierarchical 2-norm", "Hierarchical \$\\infty\$-norm", "Quasiseparable 2-norm", "Quasiseparable \$\\infty\$-norm", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevchebysheverror.png", bbox_inches="tight")

#sobolevhierarchicalapprox plots 
happroxn = [256, 512, 1024, 2048, 4096, 8192]
happroxnrtol1 = [256, 512]
happroxnrtolonehalf = [256, 512, 1024, 2048]
happroxnrtolonequarter = [256, 512, 1024, 2048]
happroxnrtoloneeighth = [256, 512, 1024, 2048]
shapproxn = [258, 514, 1026, 2050, 4098, 8194]
shapproxnrtol1 = [258, 514]
shapproxnrtolonehalf = [258, 514, 1026, 2050]
shapproxnrtolonequarter = [258, 514, 1026, 2050]
shapproxnrtoloneeighth = [258, 514, 1026, 2050]
happroxtrtol1 = [1.087512, 3.514922]
happroxtrtolonehalf = [0.954707, 3.519451, 16.377608, 70.113564]
happroxtrtolonequarter = [0.815648, 3.356983, 14.658744, 60.010490]
happroxtrtoloneeighth = [0.818033, 3.668884, 15.247772, 63.016334]
shapproxtrtol1 = [1.101955, 3.530019]
shapproxtrtolonehalf = [1.103932, 3.908312, 14.635838, 63.912565]
shapproxtrtolonequarter = [0.948741, 3.781955, 15.007895, 59.989975]
shapproxtrtoloneeighth = [0.980540, 3.425086, 15.672251, 62.028728]
happroxmemrtol1 = [260.842*2^20, 988.045*2^20]
happroxmemrtolonehalf = [256.918*2^20, 989.221*2^20, 3.791*2^30, 15.015*2^30]
happroxmemrtolonequarter = [251.754*2^20, 975.428*2^20, 3.744*2^30, 14.832*2^30]
happroxmemrtoloneeighth = [251.772*2^20,  975.718*2^20, 3.745*2^30, 14.838*2^30]
shapproxmemrtol1 = [265.379*2^20, 991.674*2^20] 
shapproxmemrtolonehalf = [263.159*2^20, 993.153*2^20, 3.763*2^30, 14.867*2^30]
shapproxmemrtolonequarter = [259.715*2^20, 985.894*2^20, 3.766*2^30, 14.877*2^30]
shapproxmemrtoloneeighth = [259.810*2^20, 986.278*2^20, 3.767*2^30, 14.886*2^30]
happroxerr2rtol1 = [1.0369479518842886e-6, 0.0001739609898486075]
happroxerr2rtolonehalf = [1.4483487158758844e-11, 2.7689185511712314e-10, 1.018054550929451e-7, 3.4063576557416353e-6]
happroxerr2rtolonequarter = [1.3990717656736871e-11, 3.4499366068669464e-11,  1.5841779795452147e-10, 1.4777672275592022e-9]
happroxerrrtoloneeighth = [1.4093983278471439e-11, 3.4855572366689275e-11, 1.4992775155059997e-10, 1.3909067848418387e-9]
shapproxerr2rtol1 = [1.0482652296181983e-6, 0.0002490236154955345]
shapproxerr2rtolonehalf = [1.82268132764888e-11, 2.167629920802664e-9, 1.1630794359612658e-7, 3.4373526014552436e-6]
shapproxerr2rtolonequarter = [1.459312380784444e-11, 3.6392287679797615e-11, 1.588526529597079e-10, 1.4910169114984896e-9]
shapproxerr2rtoloneeighth = [1.4487663339107661e-11, 3.6850484751212464e-11, 1.500634558195665e-10, 1.4110530896827213e-9]
happroxerrinfrtol1 = [7.191278861026785e-6,  0.001982636989977428]
happroxerrinfrtolonehalf = [1.2868660032199148e-10, 2.5469218137684274e-9, 1.5363493528683779e-6, 8.099969528800716e-5]
happroxerrinfrtolonequarter = [1.2818394733010798e-10, 4.391254732161636e-10, 2.341476079317889e-9, 3.7545615612441624e-8]
happroxerrinfrtoloneeighth = [1.311118899266147e-10, 4.430215268432253e-10, 2.1460334603672827e-9, 3.684506075051919e-8]
shapproxerrinfrtol1 = [7.241713929057682e-6, 0.0031550587870199293]
shapproxerrinfrtolonehalf = [1.1043826281328912e-10, 2.5177806340706837e-8, 1.894457419598546e-6, 8.602677573006321e-5]
shapproxerrinfrtolonequarter = [1.3436286237188045e-10, 4.5727300104857606e-10, 2.209150645659512e-9, 3.758882981499114e-8]
shapproxerrinfrtoloneeighth = [1.3289220401454654e-10,  4.6411152687043764e-10, 2.020672543528504e-9, 3.690086861702718e-8]

trendhapprox = happroxn -> happroxn^2
trendhapproxerr = happroxn -> happroxn^2

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(shapproxnrtol1, shapproxtrtol1, marker=".", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtolonehalf, shapproxtrtolonehalf, marker="o", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtolonequarter, shapproxtrtolonequarter, marker="^", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtoloneeighth, shapproxtrtoloneeighth, marker="x", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtoloneeighth, trendhapprox.(shapproxnrtoloneeighth).*(shapproxtrtoloneeighth[end]/trendhapprox(shapproxnrtoloneeighth[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["\$p = 1\$", "\$p = \\frac{1}{2}\$", "\$p = \\frac{1}{4}\$", "\$p = \\frac{1}{8}\$", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevhierarchicalapproxtime.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(shapproxnrtol1, shapproxmemrtol1, marker=".", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtolonehalf, shapproxmemrtolonehalf, marker="o", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtolonequarter, shapproxmemrtolonequarter, marker="^", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtoloneeighth, shapproxmemrtoloneeighth, marker="x", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtoloneeighth, trendhapprox.(shapproxnrtoloneeighth).*(shapproxmemrtoloneeighth[end]/trendhapprox(shapproxnrtoloneeighth[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage (bytes)")
PyPlot.legend(["\$p = 1\$", "\$p = \\frac{1}{2}\$", "\$p = \\frac{1}{4}\$", "\$p = \\frac{1}{8}\$", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevhierarchicalapproxmem.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(shapproxnrtol1, shapproxerr2rtol1, marker=".", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtolonehalf, shapproxerr2rtolonehalf, marker="o", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtolonequarter, shapproxerr2rtolonequarter, marker="^", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtoloneeighth, shapproxerr2rtoloneeighth, marker="x", color="k", linestyle=" ")
PyPlot.loglog(shapproxnrtoloneeighth, trendhapprox.(shapproxnrtoloneeighth).*(shapproxerr2rtoloneeighth[end]/trendhapprox(shapproxnrtoloneeighth[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("2-norm relative error")
PyPlot.legend(["\$p = 1\$", "\$p = \\frac{1}{2}\$", "\$p = \\frac{1}{4}\$", "\$p = \\frac{1}{8}\$", "\$\\mathcal{O}(n^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevhierarchicalapproxerror.png", bbox_inches="tight")

#sobolevlowrankupdate plots 
#dense
lrn = [20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200]
lrt = [0.000093, 0.000212, 0.000273, 0.000336, 0.000436, 0.000849, 0.000907, 0.001094, 0.001218, 0.001602, 0.002127, 0.003239, 0.003111, 0.003854]
lrmem = [47.338*2^10, 91.463*2^10, 149.025*2^10, 213.173*2^10, 291.079*2^10, 377.610*2^10, 467.267*2^10, 592.126*2^10, 712.267*2^10, 968.298*2^10, 1.252*2^20, 1.617*2^20, 1.994*2^20, 2.420*2^20]
lrerr2 = [3.235000863072193e-14, 5.1542565410595556e-14, 3.233815736929008e-13, 7.776318886990063e-13, 2.8488523068466026e-12, 5.247987309655516e-12, 8.477536050111922e-12, 1.7356180885214862e-11, 2.5109384298938945e-11, 7.526943190445336e-11, 2.1226984597867038e-10, 3.7883317476112523e-10, 7.162347988518194e-10, 9.165642227558561e-10]
lrerrinf = [3.424742358746337e-14, 4.6749426723839284e-14, 3.301122958499527e-13, 8.27590400126384e-13, 2.5817314358543474e-12, 3.590791643143816e-12, 5.892482567340691e-12, 1.0260282201175912e-11, 2.0545945167648615e-11, 5.255178965030569e-11, 1.319537790489885e-10, 2.2793600384426747e-10, 4.555898229267817e-10, 5.307645201174061e-10]

trendlr = lrn -> lrn^2
trendlrerr = lrn -> lrn^4

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(lrn, lrt, marker=".", color="k", linestyle=" ")
PyPlot.loglog(lrn, trendlr.(lrn).*(lrt[end]/trendlr(lrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Low-rank update", "\$\\mathcal{O}(rn^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("denselowrankupdatetime.png", bbox_inches="tight")



PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(lrn, lrerr2, marker=".", color="k", linestyle=" ")
PyPlot.loglog(lrn, lrerrinf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(lrn, trendlrerr.(lrn).*(lrerr2[end]/trendlrerr(lrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm", "\$\\infty\$-norm", "\$\\mathcal{O}(n^4)\$"])
PyPlot.grid(true)
PyPlot.savefig("denselowrankupdateerror.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()

PyPlot.loglog(lrn, lrmem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(lrn, trendlr.(lrn).*(lrmem[end]/trendlr(lrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage")
PyPlot.legend(["Low-rank update", "\$\\mathcal{O}(rn^2)\$"])
PyPlot.grid(true)
PyPlot.savefig("denselowrankupdatemem.png", bbox_inches="tight")

#banded 
blrn = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]
#blrt = [0.000259, 0.000593, 0.000616, 0.000766, 0.001113, 0.001502, 0.001662, 0.001755, 0.001898, 0.002066, 0.002383, 0.002725, 0.002736, 0.003011, 0.003161, 0.003747, 0.003597, 0.003949, 0.004055, 0.004554]
blrt = [0.000625, 0.000772, 0.001050, 0.001115, 0.001255, 0.001416, 0.001547, 0.001882, 0.001905, 0.002158, 0.002311, 0.002635, 0.003263, 0.002824, 0.002906, 0.003023, 0.003128, 0.003555, 0.003460, 0.004056]
#blrmem = [385.595*2^10, 905.839*2^10, 1.426*2^20, 2.005*2^20, 2.618*2^20, 3.266*2^20, 3.957*2^20, 4.693*2^20, 5.466*2^20, 6.275*2^20, 7.119*2^20, 7.996*2^20, 8.910*2^20, 9.876*2^20, 10.878*2^20, 11.916*2^20, 12.992*2^20, 14.100*2^20, 15.243*2^20, 16.430*2^20]
blrmem = [362.494*2^10, 821.816*2^10, 1.246*2^20, 1.689*2^20, 2.129*2^20, 2.565*2^20, 3.006*2^20, 3.453*2^20, 3.900*2^20, 4.343*2^20, 4.785*2^20, 5.221*2^20, 5.655*2^20, 6.104*2^20, 6.551*2^20, 6.995*2^20, 7.440*2^20, 7.878*2^20, 8.313*2^20, 8.754*2^20]
blrerr2 = [2.6676361477388586e-13, 2.2536343163351393e-12, 1.485891924222504e-11, 2.767220822024866e-11, 4.9144082239457487e-11, 7.96716245459242e-11, 1.1816998328085213e-10, 1.7141432005839594e-10, 2.4712645944042855e-10, 3.448444673116017e-10, 4.3264248096862705e-10, 5.00335400687661e-10, 6.21859881575199e-10, 7.520558933558054e-10, 8.843037341146594e-10, 1.0475758468341072e-9, 1.3149866966694185e-9, 1.5821187595193077e-9, 1.6936794102202159e-9, 2.0057880255306448e-9]
blrerrinf = [1.758746683932121e-13, 1.3200492767459277e-12,  6.37320396834996e-12, 1.5183564738346774e-11, 1.825491456741569e-11, 2.659957204705469e-11, 3.780001137468707e-11, 5.677471581218384e-11, 6.971309043657294e-11, 1.0805917237986098e-10, 1.200422509922772e-10, 1.2469569267816843e-10, 2.085357639899405e-10, 2.312777795523833e-10, 2.5651035674011846e-10, 2.654771995043e-10, 4.689491206202042e-10, 4.4749784170842094e-10, 4.282916817708735e-10, 5.05792661322635e-10]

trendblr = lrn -> lrn
trendblrerr = lrn -> lrn^3

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(blrn, blrt, marker=".", color="k", linestyle=" ")
PyPlot.loglog(blrn, trendblr.(blrn).*(blrt[end]/trendblr(blrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Banded low-rank update", "\$\\mathcal{O}(b^2n)\$"])
PyPlot.grid(true)
PyPlot.savefig("bandedlowrankupdatetime.png", bbox_inches="tight")



PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(blrn, blrerr2, marker=".", color="k", linestyle=" ")
PyPlot.loglog(blrn, blrerrinf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(blrn, trendblrerr.(blrn).*(blrerr2[end]/trendblrerr(blrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm", "\$\\infty\$-norm", "\$\\mathcal{O}(n^3)\$"])
PyPlot.grid(true)
PyPlot.savefig("bandedlowrankupdateerror.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()

PyPlot.loglog(blrn, blrmem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(blrn, trendblr.(blrn).*(blrmem[end]/trendblr(blrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage")
PyPlot.legend(["Banded low-rank update", "\$\\mathcal{O}(b^2n)\$"])
PyPlot.grid(true)
PyPlot.savefig("bandedlowrankupdatemem.png", bbox_inches="tight")

#hierarchical 
#not finished yet

hlrn = [258, 514, 1026, 2050, 4098, 8194, 16386, 32770]
hlrn2 = [258, 514, 1026, 2050, 4098, 8194]

hlrt = [0.007383, 0.030306, 0.099600, 0.276780, 0.782300, 2.083237, 6.822122, 18.582124]
hlrmem = [19.106*2^20, 54.570*2^20, 149.634*2^20, 391.259*2^20, 978.653*2^20, 2.311*2^30, 5.426*2^30, 12.530*2^30]
hlrerr2 = [4.874528046949264e-13, 1.3795805837290865e-12, 3.2015029976849716e-12, 6.26839117289402e-12, 1.48029550029603e-11, 3.148064479435275e-11]
hlrerrinf = [1.9374023450991713e-13, 5.112735398145106e-13, 7.181380108532032e-13, 1.4968953476080553e-12, 2.01931713166984e-12, 3.069174232346699e-12]

trendhlr = lrn -> lrn*log2(lrn)^4 
trendhlr3 = lrn -> lrn*log2(lrn)^3
trendhlrerr = lrn -> lrn*log2(lrn)^2

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(hlrn, hlrt, marker=".", color="k", linestyle=" ")
PyPlot.loglog(hlrn, trendhlr.(hlrn).*(hlrt[end]/trendhlr(hlrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Execution Time (sec)")
PyPlot.legend(["Sobolev-Chebyshev low-rank update", "\$\\mathcal{O}(n\\log^4{n})\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevchebyshevlowrankupdatetime.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(hlrn, hlrmem, marker=".", color="k", linestyle=" ")
PyPlot.loglog(hlrn, trendhlr3.(hlrn).*(hlrmem[end]/trendhlr3(hlrn[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Memory Usage (bytes)")
PyPlot.legend(["Sobolev-Chebyshev low-rank update", "\$\\mathcal{O}(n\\log^4{n})\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevchebyshevlowrankupdatemem.png", bbox_inches="tight")

PyPlot.figure(1)
PyPlot.clf()
#PyPlot.marker("o")
PyPlot.loglog(hlrn2, hlrerr2, marker=".", color="k", linestyle=" ")
PyPlot.loglog(hlrn2, hlrerrinf, marker="x", color="k", linestyle=" ")
PyPlot.loglog(hlrn2, trendhlrerr.(hlrn2).*(hlrerr2[end]/trendhlrerr(hlrn2[end])), "k")
PyPlot.xlabel("\$n\$")
PyPlot.ylabel("Relative Error")
PyPlot.legend(["2-norm", "\$\\infty\$-norm", "\$\\mathcal{O}(n\\log^2{n})\$"])
PyPlot.grid(true)
PyPlot.savefig("sobolevchebyshevlowrankupdateerror.png", bbox_inches="tight")

#hlrt = [0.007152, 0.055606, 0.365836, 1.349587, 5.934746, 22.773186, 98.452963, 416.637126]
#hlrmem = [19.775*2^20, 64.009*2^20, 192.670*2^20, 543.098*2^20, 1.435*2^30, 3.776*2^30, 9.817*2^30, 26.008*2^30]
#hlrerr2 = [5.097512629739041e-13, 1.4494264615681326e-12, 3.1385278288202637e-12, 7.009637875866412e-12, 1.4470048856403813e-11, 3.061248769059225e-11]
#hlrerrinf = [2.1467594964867655e-13, 5.21992143277588e-13, 7.077926643185893e-13, 1.3274059015521185e-12, 2.025450741829473e-12, 3.874399187720931e-12]
# hlrt = [0.000259, 0.000593, 0.000616, 0.000766, 0.001113, 0.001502, 0.001662, 0.001755, 0.001898, 0.002066, 0.002383, 0.002725, 0.002736, 0.003011, 0.003161, 0.003747, 0.003597, 0.003949, 0.004055, 0.004554]
# hlrmem = [385.595*2^10, 905.839*2^10, 1.426*2^20, 2.005*2^20, 2.618*2^20, 3.266*2^20, 3.957*2^20, 4.693*2^20, 5.466*2^20, 6.275*2^20, 7.119*2^20, 7.996*2^20, 8.910*2^20, 9.876*2^20, 10.878*2^20, 11.916*2^20, 12.992*2^20, 14.100*2^20, 15.243*2^20, 16.430*2^20]
# hlrerr2 = [2.6676361477388586e-13, 2.2536343163351393e-12, 1.485891924222504e-11, 2.767220822024866e-11, 4.9144082239457487e-11, 7.96716245459242e-11, 1.1816998328085213e-10, 1.7141432005839594e-10, 2.4712645944042855e-10, 3.448444673116017e-10, 4.3264248096862705e-10, 5.00335400687661e-10, 6.21859881575199e-10, 7.520558933558054e-10, 8.843037341146594e-10, 1.0475758468341072e-9, 1.3149866966694185e-9, 1.5821187595193077e-9, 1.6936794102202159e-9, 2.0057880255306448e-9]
# hlrerrinf = [1.758746683932121e-13, 1.3200492767459277e-12,  6.37320396834996e-12, 1.5183564738346774e-11, 1.825491456741569e-11, 2.659957204705469e-11, 3.780001137468707e-11, 5.677471581218384e-11, 6.971309043657294e-11, 1.0805917237986098e-10, 1.200422509922772e-10, 1.2469569267816843e-10, 2.085357639899405e-10, 2.312777795523833e-10, 2.5651035674011846e-10, 2.654771995043e-10, 4.689491206202042e-10, 4.4749784170842094e-10, 4.282916817708735e-10, 5.05792661322635e-10]

# trendblr = lrn -> lrn
# trendblrerr = lrn -> lrn^4

# PyPlot.figure(1)
# PyPlot.clf()
# #PyPlot.marker("o")
# PyPlot.loglog(blrn, blrt, marker=".", color="k", linestyle=" ")
# PyPlot.loglog(blrn, trendblr.(blrn).*(blrt[end]/trendblr(blrn[end])), "k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("Execution Time (sec)")
# PyPlot.legend(["Banded low-rank update", "\$\\mathcal{O}(b^2n)\$"])
# PyPlot.grid(true)
# PyPlot.savefig("bandedlowrankupdatetime.png", bbox_inches="tight")



# PyPlot.figure(1)
# PyPlot.clf()
# #PyPlot.marker("o")
# PyPlot.loglog(lrn, lrerr2, marker=".", color="k", linestyle=" ")
# PyPlot.loglog(lrn, lrerrinf, marker="x", color="k", linestyle=" ")
# PyPlot.loglog(blrn, trendlrerr.(blrn).*(blrerr2[end]/trendblrerr(blrn[end])), "k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("Relative Error")
# PyPlot.legend(["2-norm", "\$\\infty\$-norm", "\$\\mathcal{O}(n^4)\$"])
# PyPlot.grid(true)
# PyPlot.savefig("bandedlowrankupdateerror.png", bbox_inches="tight")

# PyPlot.figure(1)
# PyPlot.clf()

# PyPlot.loglog(blrn, blrmem, marker=".", color="k", linestyle=" ")
# PyPlot.loglog(blrn, trendblr.(blrn).*(blrmem[end]/trendblr(blrn[end])), "k")
# PyPlot.xlabel("\$n\$")
# PyPlot.ylabel("Memory Usage")
# PyPlot.legend(["Banded low-rank update", "\$\\mathcal{O}(b^2n)\$"])
# PyPlot.grid(true)
# PyPlot.savefig("bandedlowrankupdatemem.png", bbox_inches="tight")




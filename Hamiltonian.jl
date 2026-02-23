# This code reproduces the Hamiltonian Trajectory shown in the Appendix of the paper "Accuracy Comes at a Cost: Optimal Localisation Against a Flow"

using Pkg
Pkg.activate("fresh_env", shared=true)
Pkg.add("DifferentialEquations")

using DifferentialEquations
using PyPlot
using NLsolve


θ(x) = x < 0 ? 0 : (x == 0 ? 1/2 : 1) # Define the step function


function equation_of_motion!(du,u,p,t)    # This defines the equations of motion
    α,ε = p
    c = 2*sqrt(2*α*(1-t))
    du[1] = θ(abs(u[2])-c) *(u[2]/c/ε-sign(u[2])/ε)-1
    du[2] = 2*u[1]
end


function alpha_of_t1(t1) # This gives the trade-off parameter as a function of the time t1
    up = t1^4-t1^5
    down = 8-8*t1+2*t1^2
    return up/down
end


function swim(α,t) # This gives the swim solution
    return -sqrt(α/2/(1-t))
end


function get_p0(α) # This gives the optimal initial momentum
    sol = nlsolve(x -> alpha_of_t1(x[1]) - α, [0.2]; autodiff = AutoForwardDiff())
    t1 = sol.zero[1]
    return t1 + swim(α,t1)
end


function get_solution(α,ε,p0,q0) # This numerically solves the equation of motion for a given set of parameters and initial conditions
    tspan = (0.0,0.999999) #time span
    p = (α,ε)
    u0=[p0,q0] #initial value
    prob = ODEProblem(equation_of_motion!,u0,tspan,p) #define problem
    sol = solve(prob,abstol = 1e-15,reltol=1e-11,saveat=0.001) # solve problem
    pt = [elem[1] for elem in sol.u] # momentum over time
    qt = [elem[2] for elem in sol.u] # coordinate over time
    return sol.t, pt,qt 
end


function get_q0(α,ε,p0,q0guess = 0.0) # For a given set of parameters and initial momentum this returns the initial coordinate q0 such that q(1)≈0 with precision grain_target
    q0 = q0guess
    grain = 10^(-3) #initial guess initial precision of varying q0
    grain_target = 10^(-10) # target of precision
    last = 0 # tells if the last solution over or undershot

    while grain > grain_target # We iterate until we reach our desired level of accuracy
        t,pt,qt = get_solution(α,ε,p0,q0)
        if qt[end] > 0 # If the current guess of the initial condition overshots the final condition this clause will be activated
            q0 = q0 - grain # We correct or guess downwards by "grain"
            if last == -1 # If the last guess undershoot, we are close to the solution and can make our graining finer
                grain = grain/2
                last = 0 # This avoids to rapid adjustment of the graining
            else # If the last guess also overshot, we are not yet close to the solution
                last = 1
            end
        else    # If the current guess of the initial condition undershots the final condition this clause will be activated
            q0 = q0 + grain # We correct or guess upwards by "grain"
            if last == 1 # compare to the case of overshooting
                grain = grain/2
                last = 0
            else
                last = -1
            end
        end
    end
    return q0
end


function numerical_solver(α,ε)  # This reproduces the Hamiltonian trajectory shown in the paper
    p = (α,ε) # Parameter vector
    p0 = get_p0(α) # the initial momentum is set by the initial condition of the original problem

    plt.clf()
    fig, ax = plt.subplots(figsize = (3,2))
    ax.set(xlabel=L"Coordinate $q'$", ylabel=L"Time $t$", xlim=(-0.12,0.12), ylim=(0,1))

    properties = [["red",1],["black",2],["red",1]] # properties for plotting

    q0opt = get_q0(α,ε,p0)
    for (ip, q0) in enumerate([0.00355,q0opt,0.0036])
        t,pt, qt = get_solution(α,ε,p0,q0)
        ax.plot(qt,t,color = properties[ip][1],zorder = properties[ip][2])
    end

    t = 0:0.001:1    

    # This fills areas associated with drifting, swimming and the abyss
    plt.fill_betweenx(t,-10,-2 .*sqrt.(2*α*(1 .-t)),alpha = 0.3,color = "red",ec = "none",zorder = 0)
    plt.fill_betweenx(t,10,2 .*sqrt.(2*α*(1 .-t)).*(1+ε),alpha = 0.3,color = "red",ec = "none",zorder = 0)
    plt.fill_betweenx(t,-2 .*sqrt.(2*α*(1 .-t)),2 .*sqrt.(2*α*(1 .-t)),alpha = 0.3,zorder = 0)

    fig.savefig("Hamiltonian_Trajectory.pdf", format = "pdf",bbox_inches = "tight",pad_inches=0.01)
end

α,ε = 0.001,0.1
numerical_solver(α,ε)

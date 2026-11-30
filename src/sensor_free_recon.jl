using LinearAlgebra, Statistics, Printf

function zscore_col(x::Vector{Float64})
    mu = mean(x)
    sd = std(x; corrected=false)
    sd < 1e-12 ? zeros(length(x)) : (x .- mu) ./ sd
end

function shift_series(x::Vector{Float64}, lag_steps::Float64)
    T = length(x)
    out = zeros(T)
    for t in 1:T
        src = Float64(t) - lag_steps
        i0 = floor(Int, src)
        frac = src - i0
        c0 = clamp(i0, 1, T)
        c1 = clamp(i0 + 1, 1, T)
        out[t] = (1.0 - frac) * x[c0] + frac * x[c1]
    end
    return out
end

function regress_out_cols(y::Vector{Float64}, X::Matrix{Float64})
    p = size(X, 2)
    p == 0 && return copy(y)
    XtX = X' * X + 1e-8 * I(p)
    beta = XtX \ (X' * y)
    return y .- X * beta
end

function moving_avg(x::Vector{Float64}, half_win::Int)
    T = length(x)
    out = zeros(T)
    for t in 1:T
        lo = clamp(t - half_win, 1, T)
        hi = clamp(t + half_win, 1, T)
        out[t] = mean(x[lo:hi])
    end
    return out
end

function upper_fc_vec(bold::Matrix{Float64})
    C = cor(bold)
    N = size(bold, 2)
    vals = Float64[]
    sizehint!(vals, div(N * (N - 1), 2))
    for i in 1:(N - 1), j in (i + 1):N
        v = C[i, j]
        push!(vals, isnan(v) ? 0.0 : v)
    end
    return vals
end

function safe_r2(a::Vector{Float64}, b::Vector{Float64})
    if std(a; corrected=false) < 1e-12 || std(b; corrected=false) < 1e-12
        return 0.0
    end
    r = cor(a, b)
    return isnan(r) ? 0.0 : clamp(r^2, 0.0, 1.0)
end

function load_matrix_csv(path::String)
    rows = Vector{Vector{Float64}}()
    for line in readlines(path)
        s = strip(line)
        isempty(s) && continue
        push!(rows, [parse(Float64, tok) for tok in split(s, ',')])
    end
    T = length(rows)
    N = length(rows[1])
    M = Matrix{Float64}(undef, T, N)
    for t in 1:T, n in 1:N
        M[t, n] = rows[t][n]
    end
    return M
end

function main()
    length(ARGS) < 2 && error("Usage: julia sensor_free_recon.jl <bold_csv> <out_csv>")
    bold = load_matrix_csv(ARGS[1])
    out_csv = ARGS[2]
    T, N = size(bold)

    # Sensor-free slow arousal subspace reconstructed from low-frequency parcel SVD + slow GS
    slow_mat = zeros(T, N)
    for n in 1:N
        slow_mat[:, n] = moving_avg(bold[:, n], 7)
    end
    F = svd(slow_mat)
    svd_mode1 = zscore_col(F.U[:, 1])
    svd_mode2 = size(F.U, 2) >= 2 ? zscore_col(F.U[:, 2]) : zeros(T)

    gs = vec(mean(bold; dims=2))
    slow_gs = zscore_col(moving_avg(gs, 7))
    recon_arousal = zscore_col(0.60 .* svd_mode1 .+ 0.40 .* slow_gs)
    arousal_basis = hcat(slow_gs, svd_mode1, svd_mode2)

    # High-frequency transit lag estimation per parcel
    hf_gs = zeros(T)
    for t in 2:T
        hf_gs[t] = gs[t] - 0.85 * gs[t - 1]
    end
    hf_gs = zscore_col(hf_gs)

    lags = zeros(N)
    parcel_vasc_ref = zeros(T, N)
    for n in 1:N
        p_ts = bold[:, n]
        hf_p = zeros(T)
        for t in 2:T
            hf_p[t] = p_ts[t] - 0.85 * p_ts[t - 1]
        end
        hf_p = zscore_col(hf_p)
        best_r = -2.0
        best_lag = 0.0
        for step in -16:16
            cand = step * 0.25
            sh = shift_series(hf_gs, cand)
            r = cor(hf_p, sh)
            if !isnan(r) && r > best_r
                best_r = r
                best_lag = cand
            end
        end
        lags[n] = best_lag
        parcel_vasc_ref[:, n] = shift_series(hf_gs, best_lag)
    end

    # Sensor-free vascular component orthogonal to reconstructed slow arousal subspace
    vasc_gs = regress_out_cols(gs, arousal_basis)
    methods = ["No_GSR", "Mean_GSR", "Lag_Adjusted_GSR", "Sensor_Free_Arousal_Preserving_Reg"]
    ref_fc = upper_fc_vec(bold)
    half_t = div(T, 2)
    ref_sh_r = clamp(cor(upper_fc_vec(bold[1:half_t, :]), upper_fc_vec(bold[(half_t + 1):T, :])), -1.0, 1.0)

    open(out_csv, "w") do io
        println(io, "method,recon_arousal_r2,parcel_vasc_r2,arousal_vasc_selectivity,gs_variance_removed_frac,fc_stability_vs_raw,split_half_fc_r,mean_abs_fc")
        for m in methods
            cleaned = zeros(T, N)
            ar_sum = 0.0
            vasc_sum = 0.0
            for n in 1:N
                y = bold[:, n]
                if m == "No_GSR"
                    cleaned[:, n] = y
                elseif m == "Mean_GSR"
                    cleaned[:, n] = regress_out_cols(y, reshape(gs, T, 1))
                elseif m == "Lag_Adjusted_GSR"
                    lag_x = shift_series(gs, lags[n])
                    cleaned[:, n] = regress_out_cols(y, reshape(lag_x, T, 1))
                elseif m == "Sensor_Free_Arousal_Preserving_Reg"
                    lag_v = shift_series(vasc_gs, lags[n])
                    cleaned[:, n] = regress_out_cols(y, reshape(lag_v, T, 1))
                end
                ar_sum += safe_r2(cleaned[:, n], recon_arousal)
                vasc_sum += safe_r2(cleaned[:, n], parcel_vasc_ref[:, n])
            end
            mean_ar = ar_sum / N
            mean_vasc = vasc_sum / N
            sel = mean_ar / (mean_vasc + 1e-6)
            clean_gs = vec(mean(cleaned; dims=2))
            var_orig = max(var(gs), 1e-12)
            var_rem = clamp(1.0 - var(clean_gs) / var_orig, 0.0, 1.0)
            fc_vec = upper_fc_vec(cleaned)
            r_fc = cor(ref_fc, fc_vec)
            fc_stab = isnan(r_fc) ? 0.0 : r_fc
            sh_r = cor(upper_fc_vec(cleaned[1:half_t, :]), upper_fc_vec(cleaned[(half_t + 1):T, :]))
            split_r = isnan(sh_r) ? 0.0 : sh_r
            mean_fc = mean(abs.(fc_vec))
            @printf(io, "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", m, mean_ar, mean_vasc, sel, var_rem, fc_stab, split_r, mean_fc)
        end
    end
end

main()

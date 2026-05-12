clear all; close all; clc;

%% Section 1: Parameters
dt   = 1.0;
nk   = 250;
nx   = 3;
N_part = 2000;

sigma_imu        = 0.05;
sigma_gyro       = 0.02;
sigma_alt        = 0.02;
sigma_mag        = 0.5;
sigma_theta_init = pi/6;

sigma_p     = sigma_imu  * dt *1.5;
sigma_theta = sigma_gyro * dt *1.5;

Q   = diag([sigma_p^2, sigma_p^2, sigma_theta^2]);
Qsq = chol(Q)';
R   = sigma_alt^2;

L_map  = 50;
N_grid = 100;

%% Section 2: Terrain Map Generation
x_map = linspace(0, L_map, N_grid);
y_map = linspace(0, L_map, N_grid);
[Xgrid, Ygrid] = meshgrid(x_map, y_map);

rng(88);
raw          = randn(N_grid, N_grid);
sigma_smooth = 4;                        % rough terrain 
h_kern       = fspecial('gaussian', [31 31], sigma_smooth);
terrain_map  = imfilter(raw, h_kern, 'replicate');
terrain_map  = terrain_map * 0.5 + 2.0;
figure(6);
surf(Xgrid, Ygrid, terrain_map, 'EdgeColor', 'none');
colorbar; xlabel('x (km)'); ylabel('y (km)'); zlabel('Elevation (km)');
title('Simulated Terrain Map');
%% Section 3: True Trajectory
x_true      = zeros(nx, nk);
x_true(:,1) = [15; 15; 0];

v_true = 0.15;

for k = 1:nk-1
    omega_k         = 0.02 * sin(0.03*k);
    x_true(1,k+1)   = x_true(1,k) + v_true * cos(x_true(3,k)) * dt;
    x_true(2,k+1)   = x_true(2,k) + v_true * sin(x_true(3,k)) * dt;
    x_true(3,k+1)   = x_true(3,k) + omega_k * dt;
    x_true(3,k+1)   = mod(x_true(3,k+1) + pi, 2*pi) - pi;
    % clamp true position to map
    x_true(1,k+1)   = max(1, min(L_map-1, x_true(1,k+1)));
    x_true(2,k+1)   = max(1, min(L_map-1, x_true(2,k+1)));
end

%% Section 4: Sensor Simulation
U     = zeros(2, nk);
z     = zeros(1, nk);
z_mag = zeros(1, nk);

for k = 1:nk
    omega_k  = 0.02 * sin(0.03*k);
    U(1,k)   = v_true   + sigma_imu  * randn();
    U(2,k)   = omega_k  + sigma_gyro * randn();
    z_true   = interp2(Xgrid, Ygrid, terrain_map, x_true(1,k), x_true(2,k));
    z(k)     = z_true + sigma_alt * randn();
    z_mag(k) = x_true(3,k) + sigma_mag * randn();
end


%% Section 5: Particle Initialization
X_part      = zeros(nx, N_part, nk);
X_part(1,:,1) = rand(1,N_part) * L_map;
X_part(2,:,1) = rand(1,N_part) * L_map;
X_part(3,:,1) = sigma_theta_init * randn(1,N_part);

W0 = ones(1,N_part) / N_part;
W  = zeros(nk, N_part);
W(1,:) = W0;

xhat        = zeros(nx, nk);
Phat        = zeros(nx, nx, nk);
Inn         = zeros(1, nk);
Neff        = zeros(1, nk);
Neff_thresh = N_part / 2;

%% Section 6: Main PF Loop
for k = 1:nk-1
    X_prior = X_part(:,:,k);
    Wk      = W(k,:);

    % PREDICT
    W_part    = Qsq * randn(nx, N_part);
    X_pred    = zeros(nx, N_part);
    X_pred(1,:) = X_prior(1,:) + U(1,k) .* cos(X_prior(3,:)) * dt;
    X_pred(2,:) = X_prior(2,:) + U(1,k) .* sin(X_prior(3,:)) * dt;
    X_pred(3,:) = X_prior(3,:) + U(2,k) * dt;
    X_pred    = X_pred + W_part;
    X_pred(3,:) = mod(X_pred(3,:) + pi, 2*pi) - pi;
    X_pred(1,:) = max(0, min(L_map, X_pred(1,:)));
    X_pred(2,:) = max(0, min(L_map, X_pred(2,:)));

    % UPDATE
    z_current = z(k+1);
    % instead of for loop
    Z_hat = interp2(Xgrid, Ygrid, terrain_map, X_pred(1,:), X_pred(2,:));
    Inn_alt = z_current * ones(1,N_part) - Z_hat;
    Inn_mag = z_mag(k+1) * ones(1,N_part) - X_pred(3,:);
    Inn_mag = mod(Inn_mag + pi, 2*pi) - pi;

    L_alt = normpdf(Inn_alt, 0, sigma_alt);
    L_mag = normpdf(Inn_mag, 0, sigma_mag);
    L     = L_alt .* L_mag;

    % WEIGHT UPDATE
    Wk_unnorm = Wk .* L;
    if sum(Wk_unnorm) < 1e-300
        Wk_unnorm = ones(1,N_part);
    end
    Wk = Wk_unnorm / sum(Wk_unnorm);

    % ESTIMATE
    xhat(:,k+1)   = sum(Wk .* X_pred, 2);
    Err           = X_pred - xhat(:,k+1) * ones(1,N_part);
    Phat(:,:,k+1) = Err * diag(Wk) * Err';

    elev_hat   = interp2(Xgrid, Ygrid, terrain_map, xhat(1,k+1), xhat(2,k+1));
    Inn(k+1)   = z_current - elev_hat;

    % RESAMPLE
    Neff(k+1) = 1 / sum(Wk.^2);
    if Neff(k+1) < Neff_thresh
        CDF      = cumsum(Wk) / sum(Wk);
        CDF_plus = CDF + rand(1,N_part)*1e-6;
        iSelect  = rand(1,N_part);
        iNextGen = interp1(CDF_plus, 1:N_part, iSelect, 'nearest','extrap');
        X_part(:,:,k+1) = X_pred(:,iNextGen);
        W(k+1,:)        = ones(1,N_part) / N_part;
    else
        X_part(:,:,k+1) = X_pred;
        W(k+1,:)        = Wk;
    end
end

%% Section 7: Error Computation
t         = (0:nk-1) * dt;
pos_error = sqrt((xhat(1,:)-x_true(1,:)).^2 + (xhat(2,:)-x_true(2,:)).^2);

sig_px    = zeros(1,nk);
sig_py    = zeros(1,nk);
sig_th    = zeros(1,nk);
for k = 1:nk
    sig_px(k) = sqrt(Phat(1,1,k));
    sig_py(k) = sqrt(Phat(2,2,k));
    sig_th(k) = sqrt(Phat(3,3,k));
end

Inn_mag_est = zeros(1,nk);
for k = 1:nk
    Inn_mag_est(k) = mod(z_mag(k) - xhat(3,k) + pi, 2*pi) - pi;
end

%% MONTE CARLO
% Same raw field, only smoothing differs
rng(88);
raw = randn(N_grid, N_grid);

h_rough    = fspecial('gaussian', [31 31], 6);   
tmap_rough = imfilter(raw, h_rough, 'replicate') * 0.5 + 2.0;

h_flat     = fspecial('gaussian', [31 31], 11);  
tmap_flat  = imfilter(raw, h_flat,  'replicate') * 0.5 + 2.0;

N_mc       = 30;
RMSE_rough = zeros(N_mc, nk);
RMSE_flat  = zeros(N_mc, nk);

for terrain_type = 1:2

    if terrain_type == 1
        tmap_mc = tmap_rough;
    else
        tmap_mc = tmap_flat;
    end

    for trial = 1:N_mc

        rng(trial * 7 + terrain_type);

        % true trajectory
        xt      = zeros(nx, nk);
        xt(:,1) = [15; 15; 0];
        for k = 1:nk-1
            ok        = 0.02 * sin(0.03*k);
            xt(1,k+1) = xt(1,k) + v_true * cos(xt(3,k)) * dt;
            xt(2,k+1) = xt(2,k) + v_true * sin(xt(3,k)) * dt;
            xt(3,k+1) = mod(xt(3,k) + ok*dt + pi, 2*pi) - pi;
            xt(1,k+1) = max(1, min(L_map-1, xt(1,k+1)));
            xt(2,k+1) = max(1, min(L_map-1, xt(2,k+1)));
        end

        % sensors 
        Ut  = zeros(2, nk);
        zt  = zeros(1, nk);
        zmt = zeros(1, nk);
        for k = 1:nk
            ok       = 0.02 * sin(0.03*k);
            Ut(1,k)  = v_true + sigma_imu  * randn();
            Ut(2,k)  = ok     + sigma_gyro * randn();
            zt(k)    = interp2(Xgrid, Ygrid, tmap_mc, xt(1,k), xt(2,k)) ...
                       + sigma_alt * randn();
            zmt(k)   = xt(3,k) + sigma_mag * randn();
        end

        % particle init
        Xp      = zeros(nx, N_part);
        Xp(1,:) = rand(1, N_part) * L_map;
        Xp(2,:) = rand(1, N_part) * L_map;
        Xp(3,:) = sigma_theta_init * randn(1, N_part);
        Wk      = ones(1, N_part) / N_part;
        xh      = zeros(nx, nk);

        % PF loop
        for k = 1:nk-1

            % PREDICT
            Wp       = Qsq * randn(nx, N_part);
            Xpr      = zeros(nx, N_part);
            Xpr(1,:) = Xp(1,:) + Ut(1,k) .* cos(Xp(3,:)) * dt;
            Xpr(2,:) = Xp(2,:) + Ut(1,k) .* sin(Xp(3,:)) * dt;
            Xpr(3,:) = Xp(3,:) + Ut(2,k) * dt;
            Xpr      = Xpr + Wp;
            Xpr(3,:) = mod(Xpr(3,:) + pi, 2*pi) - pi;
            Xpr(1,:) = max(0, min(L_map, Xpr(1,:)));
            Xpr(2,:) = max(0, min(L_map, Xpr(2,:)));

            % UPDATE 
            Zh  = interp2(Xgrid, Ygrid, tmap_mc, Xpr(1,:), Xpr(2,:));
            Ia  = zt(k+1)  * ones(1,N_part) - Zh;
            Im  = mod(zmt(k+1)*ones(1,N_part) - Xpr(3,:) + pi, 2*pi) - pi;
            L   = normpdf(Ia, 0, sigma_alt) .* normpdf(Im, 0, sigma_mag);

            Wu  = Wk .* L;
            if sum(Wu) < 1e-300
                Wu = ones(1,N_part);
            end
            Wk  = Wu / sum(Wu);

            xh(:,k+1) = sum(Wk .* Xpr, 2);

            % RESAMPLE
            Ne = 1/sum(Wk.^2);
            if Ne < N_part/2
                CDF  = cumsum(Wk)/sum(Wk);
                CDFp = CDF + rand(1,N_part)*1e-6;
                iS   = rand(1,N_part);
                iN   = interp1(CDFp,1:N_part,iS,'nearest','extrap');
                Xp   = Xpr(:,iN);
                Wk   = ones(1,N_part)/N_part;
            else
                Xp = Xpr;
            end
        end

        err_trial = sqrt((xh(1,:)-xt(1,:)).^2 + (xh(2,:)-xt(2,:)).^2);
        if terrain_type == 1
            RMSE_rough(trial,:) = err_trial;
        else
            RMSE_flat(trial,:)  = err_trial;
        end
    end
    fprintf('Terrain type %d/%d complete\n', terrain_type, 2);
end

RMSE_rough_mean = mean(RMSE_rough, 1);
RMSE_flat_mean  = mean(RMSE_flat,  1);


%% Section 8: Plots


% Figure 1: Terrain + trajectory
figure(1); clf;
contourf(Xgrid, Ygrid, terrain_map, 20); colorbar; hold on;
plot(x_true(1,:), x_true(2,:), 'm--', 'LineWidth', 2);
plot(x_true(1,1),   x_true(2,1),   'go', 'MarkerSize',10,'MarkerFaceColor','g');
plot(x_true(1,end), x_true(2,end), 'rs', 'MarkerSize',10,'MarkerFaceColor','r');
xlabel('x (km)'); ylabel('y (km)');
title('Terrain Map + True UAV Trajectory');
legend('terrain','true path','start','end');

% Figure 2: Particle cloud snapshots
snap_times = [1, 15, 40, 100];
figure(2); clf;
for s = 1:4
    subplot(2,2,s);
    k_snap = snap_times(s);
    contourf(Xgrid, Ygrid, terrain_map, 10); hold on;
    scatter(X_part(1,:,k_snap), X_part(2,:,k_snap), 2, 'r', 'filled');
    plot(x_true(1,k_snap), x_true(2,k_snap), 'k*', 'MarkerSize',12,'LineWidth',2);
    title(['t = ' num2str(k_snap) 's']);
    xlabel('x (km)'); ylabel('y (km)');
end
sgtitle('Particle Cloud Evolution');

% Figure 3: State errors + 2sigma
figure(3); clf;
subplot(3,1,1);
plot_estimator(t, xhat(1,:), squeeze(Phat(1,1,:))', x_true(1,:), 'error');
title('p_x error'); ylabel('error (km)');

subplot(3,1,2);
plot_estimator(t, xhat(2,:), squeeze(Phat(2,2,:))', x_true(2,:), 'error');
title('p_y error'); ylabel('error (km)');

subplot(3,1,3);
plot_estimator(t, xhat(3,:), squeeze(Phat(3,3,:))', x_true(3,:), 'error');
title('\theta error'); ylabel('error (rad)');
sgtitle('State Errors + 2\sigma Bounds');

% Figure 4: Innovations
figure(4); clf;
subplot(2,1,1);
plot(t, Inn, 'b-'); hold on;
plot(t,  2*sigma_alt*ones(1,nk), 'r--');
plot(t, -2*sigma_alt*ones(1,nk), 'r--');
xlabel('timestep k'); ylabel('innovation (km)');
title('Altimeter Innovation'); grid;
legend('innovation','+/- 2\sigma_{alt}');

subplot(2,1,2);
plot(t, Inn_mag_est, 'b-'); hold on;
plot(t,  2*sigma_mag*ones(1,nk), 'r--');
plot(t, -2*sigma_mag*ones(1,nk), 'r--');
xlabel('timestep k'); ylabel('innovation (rad)');
title('Magnetometer Innovation'); grid;
legend('innovation','+/- 2\sigma_{mag}');
sgtitle('Filter Innovations');

% Figure 5: Monte Carlo RMSE rough vs flat
figure(5); clf;
plot(t, RMSE_rough_mean, 'b-', 'LineWidth', 2); hold on;
plot(t, RMSE_flat_mean,  'r-', 'LineWidth', 2);
xlabel('timestep k'); ylabel('mean position RMSE (km)');
title('Monte Carlo RMSE: Terrain Roughness Effect on Localization (N=30 trials)');
legend('rough terrain (\sigma_{smooth}=6)', 'flat terrain (\sigma_{smooth}=11)');
grid;
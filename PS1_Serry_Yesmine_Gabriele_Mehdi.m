% ************************************************************* %
% Problem Set 1 by Serry, Yesmine, Gabriele, and Mehdi
% ************************************************************* %
clear
clc

%% ========================================================================
%% EXERCISE 1: OLS, MLE, and Logit Estimation
%% ========================================================================

fprintf('\n EXERCISE 1: OLS, MLE, LOGIT\n\n');

%% Import dataset
fprintf('Importing imports-85.csv...\n');
T = readtable('imports-85.csv', 'TreatAsMissing', '?', 'HeaderLines', 1, 'ReadVariableNames', false);
T.Properties.VariableNames = { ...
    'symboling', 'normalized_losses', 'make', 'fuel_type', 'aspiration', ...
    'num_of_doors', 'body_style', 'drive_wheels', 'engine_location', ...
    'wheel_base', 'length', 'width', 'height', 'curb_weight', ...
    'engine_type', 'num_of_cylinders', 'engine_size', 'fuel_system', ...
    'bore', 'stroke', 'compression_ratio', 'horsepower', 'peak_rpm', ...
    'city_mpg', 'highway_mpg', 'price'};
save('imports.mat', 'T');
load('imports.mat')

% Create X matrix
X = [T.length, T.curb_weight, T.engine_size, T.horsepower, T.city_mpg, T.price]; 
X = rmmissing(X); 

% Create binary outcome
y = (X(:,6) > median(X(:,6)));
y = double(y);

% Redefine X: add constant, remove price
X = [ones(size(X,1),1), X(:,1:5)];
N = size(X,1);
K = size(X,2);

fprintf('Data prepared: N = %d, K = %d (including constant)\n', N, K);
fprintf('Binary outcome: %.1f%% above median\n\n', 100*mean(y));

%% #Reg1: Analytical OLS
fprintf('--- Reg1: Analytical OLS ---\n');
b_ols = (X'*X)\(X'*y); 
err = y - X*b_ols;
sig2 = (err'*err) / (N - K);
var = sig2 * inv(X'*X);
sd_ols = sqrt(diag(var));
t_stat = b_ols ./ sd_ols;
ols_results = [b_ols sd_ols t_stat];

fprintf('Coefficients:\n');
disp(ols_results);

%% #Reg2: Numerical OLS
fprintf('\n--- Reg2: Numerical OLS (SSR minimization) ---\n');
options = optimoptions('fminunc',...
    'TolFun',1e-12,...
    'MaxFunEvals',1e5,...      
    'MaxIter',1e4,...           
    'TolX',1e-12,...
    'Display','off');

X0 = zeros(K,1);
objfunc = @(x) ols(x,y,X);
[b_ml, fval, exitflag, output, grad1, hessian] = fminunc(objfunc, X0, options);

fprintf('Iterations: %d, SSR: %g\n', output.iterations, fval);

% Standard errors
invH = inv(hessian);
sig2_num = fval/(N-K);                        
std_ml1 = sqrt(diag(2 * sig2_num * invH));   
std_ml2 = sqrt(diag(sig2_num * inv(X'*X)));  

ml_results1 = [b_ml std_ml1 b_ml./std_ml1];
ml_results2 = [b_ml std_ml2 b_ml./std_ml2];

fprintf('Numerical coefficients match analytical: %s\n', ...
    mat2str(max(abs(b_ols - b_ml)) < 1e-6));
fprintf('Standard errors (Method 1 - Hessian):\n');
disp(ml_results1);
fprintf('Standard errors (Method 2 - Direct):\n');
disp(ml_results2);
fprintf('\n');

%% #Reg3: MLE with normal errors 
fprintf('--- Reg3: MLE (normal errors, estimating sigma) ---\n');
options = optimoptions('fminunc',...
    'TolFun',1e-12,...
    'MaxFunEvals',1e5,...
    'MaxIter',1e4,...
    'TolX',1e-12,...
    'Display','off');

% starting values include log(sigma)
beta0 = b_ols;
sigma0 = sqrt(sig2);
x0 = [beta0; log(sigma0)];

objfunc = @(x) mlnorm_full(x,y,X);
[params_mle, fval, exitflag, output, grad2, hessian] = fminunc(objfunc, x0, options);

fprintf('Iterations: %d, Neg-LL: %g\n', output.iterations, fval);

% Extract parameters
b_mlcs = params_mle(1:K);
log_sigma_mle = params_mle(K+1);
sigma_mle = exp(log_sigma_mle);

% variance-covariance matrix for [beta; log(sigma)]
vcv = inv(hessian);
se_full = sqrt(diag(vcv));

% Standard errors for beta
std_mlcs = se_full(1:K);
% Standard error for log(sigma)
se_log_sigma = se_full(K+1);
% Standard error for sigma (delta method)
se_sigma = sigma_mle * se_log_sigma;

mlcs_results = [b_mlcs std_mlcs b_mlcs./std_mlcs];

fprintf('MLE Coefficients (beta):\n');
disp(mlcs_results);
fprintf('Estimated sigma: %.6f (SE: %.6f)\n', sigma_mle, se_sigma);
fprintf('Estimated log(sigma): %.6f (SE: %.6f)\n\n', log_sigma_mle, se_log_sigma);

%% Histogram: errors vs normal
fprintf('--- Histogram: Residuals vs Normal PDF ---\n');
err = y - X*b_mlcs;
fitd = fitdist(err,'Normal');
x_pdf = linspace(min(err),max(err),100);
pdf_err = pdf(fitd,x_pdf);

figure('Name', 'Error Distribution');
histogram(err, 'Normalization', 'pdf', 'FaceColor', [0.7 0.7 0.9]);
hold on;
line(x_pdf, pdf_err, 'Color', 'r', 'LineWidth', 2);
xlabel('Residuals'); ylabel('Density');
title('Residuals vs Fitted Normal');
legend('Residuals', sprintf('N(%.3f, %.3f)', fitd.mu, fitd.sigma));
grid on;
hold off;
saveas(gcf, 'error_distribution.png');
fprintf('Saved: error_distribution.png\n\n');

%% #Reg4: Logit
fprintf('--- Reg4: Logit Model ---\n');
X0 = zeros(K,1);
options = optimset('TolFun',1e-12,...
    'MaxFunEvals',1e5,...
    'MaxIter',1e4,...
    'TolX',1e-12,...
    'Display','off');

objfunc = @(x) loglikelihood(x,X,y);
[theta_logit, fval, exitFlag, output] = fminsearch(objfunc, X0, options);

fprintf('Iterations: %d, Neg-LL: %g\n', output.iterations, fval);
fprintf('Logit Coefficients:\n');
disp(theta_logit);

%% ========================================================================
%% EXERCISE 2: Simulated Maximum Likelihood
%% ========================================================================

clear
clc

fprintf('\n EXERCISE 2: SIMULATED MLE \n\n');

%% Generate fake dataset
N = 10000;
X = randn(N,3) + 2;
theta = [-1; 1; 0];

fprintf('Sample size: N = %d\n', N);
fprintf('True parameters: theta = [%.1f, %.1f, %.1f]\n\n', theta);

% Generate errors
epsi = evrnd(0,1,N,3);

% Calculate utilities
u = [X(:,1)*theta(1)+epsi(:,1), X(:,2)*theta(2)+epsi(:,2), X(:,3)*theta(3)+epsi(:,3)];

% Generate outcomes
[~, y] = max(u, [], 2);

% Count choices
n1 = sum(y==1);
n2 = sum(y==2);
n3 = sum(y==3);

fprintf('Choice distribution:\n');
fprintf('  Alternative 1 (theta1=-1): %d (%.1f%%) - LOWEST (negative param)\n', n1, 100*n1/N);
fprintf('  Alternative 2 (theta2=+1): %d (%.1f%%) - HIGHEST (positive param)\n', n2, 100*n2/N);
fprintf('  Alternative 3 (theta3= 0): %d (%.1f%%) - MIDDLE (neutral param)\n\n', n3, 100*n3/N);

save('fake_dataset_ex2.mat', 'N', 'X', 'theta', 'epsi', 'u', 'y', 'n1', 'n2', 'n3');

%% Grid Search
fprintf('Grid Search for SML Estimation\n');

e1 = linspace(-1.5, -0.01, 21);
e2 = linspace(0.01, 1.5, 21);
e3 = 0;

n_t1 = length(e1); 
n_t2 = length(e2);
n_t3 = length(e3);

fprintf('Grid specification:\n');
fprintf('  theta1: [%.2f, %.2f] with %d points\n', min(e1), max(e1), n_t1);
fprintf('  theta2: [%.2f, %.2f] with %d points\n', min(e2), max(e2), n_t2);
fprintf('  theta3: FIXED at %.2f\n', e3);
fprintf('  Total evaluations: %d x %d x %d = %d\n\n', n_t1, n_t2, n_t3, n_t1*n_t2*n_t3);

% Generate simulation draws
ns = 100;
epsi_sim = evrnd(0,1,N,3,ns);
fprintf('Simulations per grid point: %d\n', ns);
fprintf('Running grid search...\n\n');

% Grid search
llfirst = zeros(n_t1, n_t2, n_t3);
tic;

for i = 1:n_t1 
    for j = 1:n_t2 
        for h = 1:n_t3
            Prob_sim = zeros(N,3);
            t_guess = [e1(i); e2(j); e3(h)];
            
            for sim = 1:ns
                 u_sim = [X(:,1)*t_guess(1), X(:,2)*t_guess(2), X(:,3)*t_guess(3)] + epsi_sim(:,:,sim);
                 [~, max_idx] = max(u_sim, [], 2);
                 for k=1:3
                     Prob_sim(:,k) = Prob_sim(:,k) + (max_idx==k);
                 end
            end 
            
            Prob_sim = Prob_sim / ns;
            Prob_sim = max(Prob_sim, 1e-15);
            
            ll_val = 0;
            for k=1:3
                ll_val = ll_val + sum(log(Prob_sim(y==k, k)));
            end
            llfirst(i,j,h) = ll_val;
        end
    end
    if mod(i,5) == 0
        fprintf('  Progress: %d/%d rows (%.0f%%)\n', i, n_t1, 100*i/n_t1);
    end
end

elapsed = toc;
fprintf('\nGrid search complete in %.1f seconds\n\n', elapsed);

[max_val, idx] = max(llfirst(:));
[i_b, j_b, h_b] = ind2sub(size(llfirst), idx);

fprintf('GRID SEARCH RESULTS:\n');
fprintf('  theta1_hat = %7.4f  (true: %6.2f, error: %7.4f)\n', e1(i_b), theta(1), e1(i_b)-theta(1));
fprintf('  theta2_hat = %7.4f  (true: %6.2f, error: %7.4f)\n', e2(j_b), theta(2), e2(j_b)-theta(2));
fprintf('  theta3_hat = %7.4f  (true: %6.2f, error: %7.4f)\n', e3(h_b), theta(3), e3(h_b)-theta(3));
fprintf('  Max Log-Likelihood: %.2f\n\n', max_val);

%% Visualization
fprintf('Creating SML surface visualization\n');
[th1, th2] = meshgrid(e1, e2);

figure('Name', 'SML Surface', 'Position', [100 100 1200 400]);

subplot(1,3,1);
mesh(th1, th2, llfirst(:,:,1)');
xlabel('\theta_1'); ylabel('\theta_2'); zlabel('SLL');
title('Mesh View');
grid on;

subplot(1,3,2);
surf(th1, th2, llfirst(:,:,1)');
xlabel('\theta_1'); ylabel('\theta_2'); zlabel('SLL');
title(sprintf('SLL Surface (%d sims)', ns));
shading interp;
grid on;
colorbar;
hold on;
plot3(e1(i_b), e2(j_b), max_val, 'r*', 'MarkerSize', 15, 'LineWidth', 2);
hold off;

subplot(1,3,3);
contourf(th1, th2, llfirst(:,:,1)', 20);
xlabel('\theta_1'); ylabel('\theta_2');
title('Contour Plot');
colorbar;
hold on;
plot(e1(i_b), e2(j_b), 'r*', 'MarkerSize', 15, 'LineWidth', 2, 'DisplayName', 'Grid Maximum');
plot(theta(1), theta(2), 'wo', 'MarkerSize', 10, 'LineWidth', 2, 'MarkerFaceColor', 'white', 'DisplayName', 'True Value');
legend('Location', 'best');
hold off;

saveas(gcf, 'sml_surface.png');
fprintf('Saved: sml_surface.png\n\n');

%% Optimization with fminsearch
fprintf('Continuous Optimization with fminsearch \n');

options = optimset('TolFun',1e-12,...
    'MaxFunEvals',1e5,...
    'MaxIter',1e4,...
    'TolX',1e-12,...
    'Display','off');

theta_store = zeros(10,3);
fval_store = zeros(10,1);

for s = 1:10 
    % Random starting values for theta1 and theta2 only
    th1_start = -1.5 + rand()*(-0.01 - (-1.5));
    th2_start = 0.01 + rand()*(1.5 - 0.01);
    x0_2d = [th1_start; th2_start];
    
    % optimize only 2 parameters
    objfunc = @(th12) sml_logit_2param(th12, y, X, epsi_sim);
    [th12_hat, fval, exitFlag, output] = fminsearch(objfunc, x0_2d, options);
    
    % Reconstruct full 3-parameter vector with theta3=0
    theta_sim = [th12_hat(1); th12_hat(2); 0];
    
    theta_store(s,:) = theta_sim';
    fval_store(s,:) = fval;
    
    fprintf('Run %2d: Iter=%4d, Neg-LL=%9.4f, theta=[%7.4f, %7.4f, %7.4f]\n', ...
        s, output.iterations, fval, theta_sim(1), theta_sim(2), theta_sim(3));
end

[best_fval, best_idx] = min(fval_store);
theta_best = theta_store(best_idx, :)';

fprintf('\nBEST RESULT (Run #%d):\n', best_idx);
fprintf('  theta1_hat = %7.4f  (true: %6.2f, error: %7.4f)\n', theta_best(1), theta(1), theta_best(1)-theta(1));
fprintf('  theta2_hat = %7.4f  (true: %6.2f, error: %7.4f)\n', theta_best(2), theta(2), theta_best(2)-theta(2));
fprintf('  theta3_hat = %7.4f  (true: %6.2f, error: %7.4f) [FIXED]\n', theta_best(3), theta(3), theta_best(3)-theta(3));
fprintf('  Negative Log-Likelihood: %.4f\n', best_fval);
fprintf('  Positive Log-Likelihood: %.4f\n\n', -best_fval);

%% Comparison
fprintf(' COMPARISON: GRID vs OPTIMIZATION \n');
fprintf('%-12s %12s %12s %12s %12s\n', 'Parameter', 'True', 'Grid', 'Optim', 'Grid-Optim');
fprintf('%s\n', repmat('-', 1, 65));
fprintf('%-12s %12.4f %12.4f %12.4f %12.6f\n', 'theta1', theta(1), e1(i_b), theta_best(1), e1(i_b)-theta_best(1));
fprintf('%-12s %12.4f %12.4f %12.4f %12.6f\n', 'theta2', theta(2), e2(j_b), theta_best(2), e2(j_b)-theta_best(2));
fprintf('%-12s %12.4f %12.4f %12.4f %12.6f\n', 'theta3', theta(3), e3(h_b), theta_best(3), e3(h_b)-theta_best(3));
fprintf('%s\n', repmat('-', 1, 65));
fprintf('%-12s %12s %12.2f %12.2f %12.6f\n', 'Log-Lik', '', max_val, -best_fval, max_val-(-best_fval));
fprintf('%s\n\n', repmat('-', 1, 65));

%% ========================================================================
%% LOCAL FUNCTIONS
%% ========================================================================

function val = ols(beta, y, X)
    res = y - X*beta;
    val = sum(res.^2);
end

function val = mlnorm_full(x, y, X)
    % MLE estimating [beta; log(sigma)]
    K = size(X,2);
    beta = x(1:K);
    log_sigma = x(K+1);
    sigma = exp(log_sigma);
    
    if sigma <= 0
        val = 1e10;
        return;
    end
    
    N = length(y);
    res = y - X*beta;
    ll = -N*log(sigma) - (N/2)*log(2*pi) - (1/(2*sigma^2))*(res'*res);
    val = -ll;
end

function val = loglikelihood(beta, X, y)
    xb = X*beta;
    p = 1 ./ (1 + exp(-xb));
    p = max(min(p, 1 - 1e-15), 1e-15); 
    ll = sum(y .* log(p) + (1 - y) .* log(1 - p));
    val = -ll; 
end

function val = sml_logit_2param(th12, y, X, epsi_sim)
    %  Optimize only theta1 and theta2, theta3 fixed at 0
    
    % Check bounds
    if th12(1) < -1.5 || th12(1) > -0.01 || th12(2) < 0.01 || th12(2) > 1.5
        val = 1e12;
        return;
    end
    
    % Construct full theta with theta3=0
    theta_full = [th12(1); th12(2); 0];
    
    % Call main SML function
    val = sml_logit(theta_full, y, X, epsi_sim);
end

function val = sml_logit(theta_in, y, X, epsi_sim)
    % Main SML objective function
    [N, ~, ns] = size(epsi_sim);
    Prob_sim = zeros(N, 3);
    
    for sim = 1:ns
        u_sim = [X(:,1)*theta_in(1), X(:,2)*theta_in(2), X(:,3)*theta_in(3)] + epsi_sim(:,:,sim);
        [~, max_idx] = max(u_sim, [], 2);
        for k = 1:3
            Prob_sim(:, k) = Prob_sim(:, k) + (max_idx == k);
        end
    end
    
    Prob_sim = Prob_sim / ns;
    Prob_sim = max(Prob_sim, 1e-15);
    
    ll = 0;
    for k = 1:3
        ll = ll + sum(log(Prob_sim(y==k, k)));
    end
    
    val = -ll;
end

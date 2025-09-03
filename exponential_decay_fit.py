import numpy as np
import math 
import matplotlib.pyplot as plt


#The equation is y = y0*exp(-t/τ) and the values measurements are below. We use the chi-square estimator. 
# A/A  t(min)   y    σy
# 1    1      69.4  13.9
# 2    2      40.8  8.2
# 3    3      44.4  8.9
# 4    4      27.7  5.5
# 5    5      17.1  3.4
# 6    6      12.3  2.5
# 7    7      7.8   1.6
# 8    8      5.9   1.2
# 9    9      7.2   1.4
# 10   10     3.9   0.8

#The table values:
t_values       = np.array(([1,   2,    3,    4,    5,    6,    7,   8,   9,   10]))
y_values       = np.array([69.4, 40.8, 44.4, 27.7, 17.1, 12.3, 7.8, 5.9, 7.2, 3.9])
sigma_y_values = np.array([13.9, 8.2,  8.9,  5.5,  3.4,  2.5,  1.6, 1.2, 1.4, 0.8])

#The equation becomes linear (lny = (-1/τ)*t + ln(y0)) with b = -1 / τ and y0 = exp(a).
#The ln of y-values:
lny_values       = np.log(y_values)
sigma_lny_values = sigma_y_values / y_values #Tthe σ(lny) = d(lny)/dy * σy = σy/y

#Weights in chi-square regression (W = 1 / σ^2 ):
weights = 1 / (sigma_lny_values * sigma_lny_values)

#Calculate the necessary sums in order to estimate the a and b coefficients:
sum_wxy = np.sum(weights * t_values * lny_values)
sum_w   = np.sum(weights)
sum_wx  = np.sum(weights * t_values)
sum_wy  = np.sum(weights * lny_values)
sum_wx2 = np.sum(weights * t_values * t_values)

#Coefficients a and b using chi-square method:
b = ((sum_wxy) * (sum_w)   - (sum_wx)  * (sum_wy))   /  ((sum_wx2) * (sum_w) - (sum_wx) ** 2)
a = ((sum_wy)  * (sum_wx2) - (sum_wxy) * (sum_wx))   /  ((sum_w) * (sum_wx2) - (sum_wx) ** 2)

#Errors of the coefficients a and b using chi-square method:
sigma_b = ( (sum_w) / ((sum_w) * (sum_wx2) - (sum_wx) ** 2) ) ** (1/2)
sigma_a = ( (sum_wx2) / ((sum_w) * (sum_wx2) - (sum_wx) ** 2) ) ** (1/2)

#Correlation between a and b: 
rho = (-sum_wx) / (sum_w * sum_wx2) ** (1/2)
print("rho = ", rho)

#Covariance matrix of a and b coefficients: 
cov_ab = np.array([[      sigma_a ** 2,      rho * sigma_a * sigma_b], 
                   [rho * sigma_a * sigma_b,      sigma_b ** 2      ]])

#Finaly, we obtain the y0 and τ coefficients:
y0 = np.exp(a)
τ  = - 1 / b

#The errors of y0 and τ coefficients using error propagation:
sigma_y0 = np.abs(y0 * sigma_a)
sigma_τ  = np.abs(sigma_b / b)

print("###################")
print("The constants are: ")
print("a = ", a, "±", sigma_a)
print("b = ", b, "±", sigma_b)
print("y0 = ", y0, "±", sigma_y0)
print("τ  = ", τ, "±", sigma_τ)

#The covariance matrix for the coefficients:
cov_ab = np.array([[      sigma_a ** 2,      rho * sigma_a * sigma_b], 
                   [rho * sigma_a * sigma_b,        sigma_b ** 2      ]])
cov_y0τ = np.array([[      sigma_y0 ** 2,      rho * sigma_y0 * sigma_τ], 
                   [rho * sigma_y0 * sigma_τ,        sigma_τ ** 2      ]])

print("#############################################")
print("The covariance matrix of a and b values is: ")
print(cov_ab)
print("The covariance matrix of y0 and τ values is: ")
print(cov_y0τ)

#======================================================================================
#For t = 15 mins:
time = 15 

#The y-value:
y_15mins = np.exp(np.log(y0) - time / τ)

#Using error propagation in y = y0 * exp(-time/τ), we find the error in y-value for t=15mins:
dydy0=np.exp(-time/τ)
dydτ=(y0*time)/(τ*τ)*np.exp(-time/τ)
sigma_y_15mins  = ((dydy0 * sigma_y0) ** 2 + (dydτ * sigma_τ) ** 2 + 2 * (-rho) * dydy0 * dydτ 
                                                                * sigma_y0 * sigma_τ) ** (1/2)

print("#############################################")
print("In t = 15 mins, the y(15) is:")
print("y(15) = ", y_15mins, "±", sigma_y_15mins)

#Determine the function & the errors for the plot:
t = np.linspace(0, 14, 7000)
y = y0 * np.exp(-t/τ)

dydy0_t = np.exp(-t/τ)
dydτ_t = (y0*t)/(τ*τ)*np.exp(-t/τ)

sigma_y_t  = ((dydy0_t * sigma_y0) ** 2 + (dydτ_t * sigma_τ) ** 2 + 2 * (-rho) * dydy0_t * dydτ_t 
                                                                      * sigma_y0 * sigma_τ) ** (1/2)

#Plot of the measurements and chi-square estimation:
plt.errorbar(t_values, y_values, yerr = sigma_y_values, fmt='o', color = "red", alpha = 0.4, label="Table measurements with errors")
plt.plot(t, y, color = "black", alpha = 1.0, label="Estimation with linear regression")
plt.plot(t, y + sigma_y_t, color = "pink", alpha = 1.0, label="Zone of uncertainty")
plt.plot(t, y - sigma_y_t, color = "pink", alpha = 1.0, label = None)
plt.xlabel('time [mins]')
plt.xlim(0, 14)
plt.ylim(0, 90)
plt.ylabel('y')
plt.title('y(t) function. Estimation using linear regression method.')
plt.legend()
plt.grid(True)
plt.show()






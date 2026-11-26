library(caret)
library(glmnet)

mydata=read.csv("/Users/tatevhakobyan/Downloads/tecator.csv")
head(mydata)
summary(mydata)
colnames(mydata)
names(mydata)


set.seed(12345)
n=nrow(mydata)
id=sample(1:n, floor(n*0.5))
train=mydata[id,]
test=mydata[-id,]



drop_cols <- c("Sample","Protein","Moisture")

train2 <- train[, !(names(mydata) %in% drop_cols)]
test2  <- test[,  !(names(mydata)  %in% drop_cols)]



# linear model
fit <- lm(Fat ~ ., data = train2)
summary(fit)

# making predictions on the training set

train_predictions <- predict(fit, newdata = train2)

# Calculate the Training MSE
train_actuals <- train2$Fat
train_mse <- mean((train_actuals - train_predictions)^2)

# Print the Training MSE
print(paste("Training MSE:", train_mse))

# Make predictions on the test set
test_predictions <- predict(fit, newdata = test2)

# Calculate the Test MSE
test_actuals <- test2$Fat
test_mse <- mean((test_actuals - test_predictions)^2)

# Print the Test MSE
print(paste("Test MSE:", test_mse))


# we have a huge difference between the training MSE and test MSE, which indicated overfitting, we have a lot of variables and very little observations (around 107 rows of data)
############ more concise version

# mse <- function(y, yhat) mean((y - yhat)^2)

# train_mse <- mse(trainS$Fat, predict(fit, trainS))
# test_mse  <- mse(testS$Fat,  predict(fit, testS))

# train_mse
# test_mse

############

# 2.Lasso model

# scaling for lasso model
scaler=preProcess(train2)
trainS=predict(scaler,train2)
testS=predict(scaler,test2)

ncol(trainS)
names(trainS)


#covariates = trainS[,1:100]
#response = trainS[, 101]


#cvfit <- cv.glmnet(as.matrix(covariates), response, alpha = 1, family = "gaussian")
#plot(cvfit)

# 
# cost function
# minimize (1/n) Σᵢ (yᵢ − w₀ − Σⱼ wⱼxᵢⱼ)² + λ Σⱼ |wⱼ|


# 3.Fitting the LASSO regression model 

X_train <- as.matrix(trainS[, names(trainS) != "Fat"])
y_train <- trainS$Fat

lasso_fit <- glmnet(X_train, y_train, alpha = 1, family = "gaussian")

plot(lasso_fit, xvar = "lambda", label = TRUE)

fit_lasso$lambda[fit_lasso$df == 3]
log(fit_lasso$lambda[fit_lasso$df == 3])

# 4. Ridge vs Lasso


ridge_fit <- glmnet(X_train, y_train, alpha = 0, family = "gaussian")

plot(ridge_fit, xvar = "lambda", label = TRUE)

# comparing the plots side by side
par(mfrow = c(1, 2), mar = c(5, 5, 6, 2))
plot(lasso_fit, xvar = "lambda", main = "LASSO")
plot(ridge_fit, xvar = "lambda", main = "Ridge")
par(mfrow = c(1, 1))

# LASSO performs variable selection and ridge only shrinks.



# 5. CV plot
set.seed(12345)
cv_lasso <- cv.glmnet(X_train, y_train, alpha = 1, family = "gaussian")   # default: 10 folds

plot(cv_lasso)   # CV score (MSE) vs log(lambda)


# Optimal λ and number of variables
lambda_opt <- cv_lasso$lambda.min
log(lambda_opt)
cv_lasso$nzero[cv_lasso$lambda == lambda_opt]

#b <- coef(cvfit, s = "lambda.min")
#sum(b[-1] != 0)                    # number of chosen channels (excluding intercept)
#rownames(b)[as.numeric(b) != 0]   



# log λ = −4
i_opt <- which(cv_lasso$lambda == lambda_opt)
i_m4  <- which.min(abs(log(cv_lasso$lambda) + 4))
cv_lasso$cvm[c(i_opt, i_m4)]   # mean CV error at the optimum and at -4
cv_lasso$cvup[i_opt]           # upper bound of the optimum's error bar


# pred <- predict(cv_lasso, newx = x_test, s = "lambda.min")
# plot(y_test, pred, xlab = "Test Fat", ylab = "Predicted Fat")
# abline(0, 1, col = "red")
# mse(y_test, pred)




# Theoretical question 1

# What are the practical approaches for reducing the expected new data error,
# according to the book? 

p78-79

E_new = E_train + generalisation gap, so both terms must be small,
and E_new will on average not be smaller than E_train (p. 78). 
If E_train is already much larger than the required error, the problem and method should be rethought rather than cross-validated (p. 78). 
Collecting more training data is often a safe bet, since the generalisation gap and E_new typically shrink as n grows (p. 79). 
If E_hold-out ≈ E_train, the model may be underfitting, so flexibility should be increased by loosening regularisation or adding parameters (p. 79). 
If E_train is close to zero but E_hold-out is not, the model may be overfitting, so flexibility should be reduced by tightening regularisation or reducing the model order (p. 79).



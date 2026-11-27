# 1. Import, remove duration and partitioning 40/30/30
library(tree)

data <- read.csv("bank-full.csv", sep = ";", stringsAsFactors = TRUE)

data$duration <- NULL
data$y <- factor(data$y, levels = c("no", "yes"))

n <- dim(data)[1]
set.seed(12345)
id <- sample(1:n, floor(n*0.4))
train <- data[id, ]

id1 <- setdiff(1:n, id)
set.seed(12345)
id2 <- sample(id1, floor(n*0.3))
valid <- data[id2, ]

id3 <- setdiff(id1, id2)
test <- data[id3, ]

# 2. Fit decision trees and change the default settings 
misclass <- function(pred, truth) mean(pred != truth)
# a) Decision Tree with default settings 
fit_a <- tree(y ~ ., data = train)

# b) Smallest allowed node size = 7000
fit_b <- tree(y ~ ., data = train, control = tree.control(nobs = nrow(train), minsize = 7000))

# c) Minimum deviance = 0.0005
fit_c <- tree(y ~ ., data = train, control = tree.control(nobs = nrow(train), mindev = 0.0005))

fits <- list(a = fit_a, b = fit_b, c = fit_c)

res <- t(sapply(fits, function(f) {
  c(train = misclass(predict(f, train, type = "class"), train$y),
    valid = misclass(predict(f, valid, type = "class"), valid$y),
    leaves = sum(f$frame$var == "<leaf>"))
}))

print(round(res,4))

# If we keep the results to 4 decimal place then the tree with default settings and the tree
# with modified node size have the same results for both training and validation 
# misclassification rates. However the second tree has a smaller size with only 5 leaves therefore
# we would say that it is the best one 
# Changing the smallest allowed node size into 7000 (default 10) forbids splitting small nodes and
# thus makes the tree smaller. On the other hand, a node is spliited only if its deviance is at 
# least the minimum deviance x root deviance. By lowering it to 0.005 we are allowing more splits 
# and thus the tree becomes much larger. Training error decreases as the tree grows but the 
# validation error rises.

# 3. Optimal tree depth for tree 2c. Study the tree up to 50 leaves 
max_leaves <- min(50, sum(fit_c$frame$var == "<leaf>"))
sizes <- 2:max_leaves

dev_train <- numeric(length(sizes))
dev_valid <- numeric(length(sizes))

for (i in seq_along(sizes)){
  pruned <- prune.tree(fit_c, best = sizes[i]) #prunes down to best subtree w size[i] leaves using cost-complexity pruning 
  dev_train[i] <- deviance(pruned) #returns deviance on the training data  
  dev_valid[i] <- deviance(predict(pruned, valid, type = "tree")) #return a tree object whose deviance computed on valid data 
}

# A graph of dependence of deviances and number of leaves for both training and validation data 
plot(sizes, dev_train, type = "b", col = "blue", pch = 16, #b for both points and connecting lines, 16 dots 
     ylim = range(c(dev_train, dev_valid)), #make sure the range covers both curves 
     xlab = "Number of leaves", ylab = "Deviance")

lines(sizes, dev_valid, type = "b", col = "red", pch = 16) #valid curve

legend("topright", legend = c("Training", "Validation"),
       col = c("blue", "red"), lty = 1, pch = 16) #line type and plotting char

opt_leaves <- sizes[which.min(dev_valid)]

opt_tree <- prune.tree(fit_c, best = opt_leaves)
par(mar = c(1, 1, 1, 1))
plot(opt_tree, type = "uniform")
text(opt_tree, pretty = 0, cex = 0.7)


# Intepret in terms of bias-variance tradeoff 
# For small trees aka trees with a small number of leaves, we have high bias and low variance,
# they are too simple and it underfits thus both the training and validation error are high
# On the other hand, large trees overfit and memorize the training data, therefore the training 
# error keeps decreasing while validation error reach a minimum and then rises again. Trees with 
# a higher number of leaves have low bias and high variance 

# Report the optimal amount of leaves and which variables seem to be most important 
opt_leaves
#The most optimal number of leaves is 22 

summary(opt_tree)$used #used refers to variables actually appear in splits 
# The variables that appear up top are the most important ones, so poutcome, month, 
# contact and pdays. They are the ones that are used to create the first splits, aka 
# the ones that give largest impurity reductions. 


# Interpret the info provided by the tree structure 
# Most leaves predict "no" which suggests the imbalance in the bank marketing data,
# where most clients say no. 
# Predictive variables: poutcome dominates, followed by month, contact, pdays, housing, day, and age. Seasonality (month) and the history with the client (poutcome, pdays) matter most.
# The bottom is overgrown. Many splits at the bottom lead to leaves with the same 
# prediction ("no", "no"), so they add complexity without changing the classification. 
# Those splits only reduce deviance slightly, which suggests the tree is overfitted.


# 4. Confusion matrix, accuracy and F1 score for test data using optimal model from 3
conf_metrics <- function(pred, truth){
  pred <- factor(pred, levels = c("yes", "no"))
  cm <- table(Observed = truth, Predicted = pred)
  TP <- cm["yes", "yes"]
  FN <- cm["yes", "no"]
  FP <- cm["no", "yes"]
  TN <- cm["no", "no"]
  accuracy <- (TP + TN)/sum(cm)
  precision <- TP/(TP + FP)
  recall <- TP/(TP + FN)
  f1 <- (2 * precision * recall)/(precision + recall)
  list(Confusion_matrix = cm, Accuracy = accuracy, F1 = f1)
}

pred4 <- predict(opt_tree, test, type = "class")
m4 <- conf_metrics(pred4, test$y)
m4
# Whether the model has a good predictive power 
# Since the model has an accuracy of 89% it would be fair to say that it has a 
# good predictive power if we based the answer on accuracy only. However since 
# our data is imbalanced, judging the model's predictive power based on accuracy
# only would be misleading. Here the model gives out a F1 score value of 0.22 
# which is pretty low, thus we can say that the model does not have a good 
# predictive power 

# Which of the measures should be preferred here (accuracy vs F1)
# Since the data is heavily imbalanced, F1 would be preferred here 
# because it ignores the True Negative and focuses only on how well the 
# model finds the "yes" class


# 5. Decision tree classification of test data with given loss matrix 
L <- matrix(c(0, 5, 1, 0), nrow = 2, byrow = TRUE,
            dimnames = list(Observed = c("yes", "no"), Predicted = c("yes", "no")))

prob_tree <- predict(opt_tree, test, type ="vector")
prob_tree # columns no yes 

p_yes <- prob_tree[, "yes"] #prob of yes for each obs
loss_yes <- (1 - p_yes) * L["no", "yes"] #expected loss for each decision
loss_no <- p_yes * L["yes", "no"]

pred5 <- ifelse(loss_yes < loss_no, "yes", "no")

# The confusion matrix for test data 
m5 <- conf_metrics(pred5, test$y)
m5 

# Compare the results with results from 4, discuss how rates changed and why
cbind(step4 = c(m4$Accuracy, m4$F1),
      step5 = c(m5$Accuracy, m5$F1))
# Comparing to step 4, the accuracy of step 5 goes down a bit, however the F1 
# score goes up and doubles that of step 4. As we discussed, because of the 
# imbalance in the data it would be more suitable to use F1 score to evaluate 
# the predictive power of the models 

# 6. Use optimal tree and logistic regression to classify test data 
# Logistic regression
glm_fit <- glm(y ~ ., data = train, family = binomial) #fits a logistic regression 
p_glm <- predict(glm_fit, newdata = test, type = "response") #give p(yes) for each obs in form of a vector 

# Tree probabilities for "yes"
p_tree <- predict(opt_tree, test, type = "vector")[, "yes"] #giv p(yes) for each obs 

pis <- seq(0.05, 0.95, by = 0.05) #values of pi as mentioned in instructions 

roc_points <- function(p, truth, pis) {
  #For each threshold pi, the inner function computes a set of metrics. sapply collects the results 
  #into a matrix with one column per threshold, and t() flips it so each row is a threshold.
  t(sapply(pis, function(pi) { 
    pred <- factor(ifelse(p > pi, "yes", "no"), levels = c("no", "yes")) #fixed levels to prevent missing yes column at extreme threshold
    cm <- table(truth, pred)
    TP <- cm["yes", "yes"]
    FN <- cm["yes", "no"]
    FP <- cm["no", "yes"] 
    TN <- cm["no", "no"]
    c(TPR = TP / (TP + FN), FPR = FP / (FP + TN),
      precision = ifelse(TP + FP == 0, NA, TP / (TP + FP)))
  }))
}

roc_tree <- roc_points(p_tree, test$y, pis)
roc_glm  <- roc_points(p_glm,  test$y, pis)

roc_tree

# Plots FPR on the x-axis and TPR on the y-axis, one point per threshold, joined by lines. 
# The tree is drawn in blue
# Fixing xlim and ylim to 0-1 keeps the axes comparable.
plot(roc_tree[, "FPR"], roc_tree[, "TPR"], type = "b", col = "blue", pch = 16,
     xlim = c(0, 1), ylim = c(0, 1), xlab = "FPR", ylab = "TPR", main = "ROC curves")
# the logistic regression is added in red
lines(roc_glm[, "FPR"], roc_glm[, "TPR"], type = "b", col = "red", pch = 16)

legend("bottomright", legend = c("Optimal tree", "Logistic regression"),
       col = c("blue", "red"), lty = 1, pch = 16)



#Precision-recall curve could be a better option here since
plot(roc_tree[, "TPR"], roc_tree[, "precision"], type = "b", col = "blue", pch = 16,
     xlim = c(0, 1), ylim = c(0, 1), xlab = "Recall", ylab = "Precision",
     main = "Precision-recall curves")
lines(roc_glm[, "TPR"], roc_glm[, "precision"], type = "b", col = "red", pch = 16)

legend("topright", legend = c("Optimal tree", "Logistic regression"),
       col = c("blue", "red"), lty = 1, pch = 16)












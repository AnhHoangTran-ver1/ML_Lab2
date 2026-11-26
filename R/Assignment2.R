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
       col = c("blue", "red"), lty = 1, pch = 16)

opt_leaves <- sizes[which.min(dev_valid)]
opt_leaves

opt_tree <- prune.tree(fit_c, best = opt_leaves)
summary(opt_tree)$used #used refers to variables actually appear in splits 

plot(opt_tree)
text(opt_tree, pretty = 0, cex = 0.7) #add split labels 

# Intepret in terms of bias-variance tradeoff 
# Report the optimal amount of leaves and which variables seem to be most important 
# Interpret the info provided by the tree structure 















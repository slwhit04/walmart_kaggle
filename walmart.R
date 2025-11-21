# Libraries
library(tidyverse)
library(tidymodels)
library(lubridate)
library(vroom)

## Read Data
train <- vroom("./train.csv")
test <- vroom("./test.csv")
features <- vroom("./features.csv")


########################################
## STEP 1: Impute Markdowns + New Vars ##
########################################

features_clean <- features %>%
  # 1. Replace NA in MarkDown columns with 0
  mutate(across(starts_with("MarkDown"), ~ replace_na(., 0))) %>%
  
  # 2. Create Total Markdown
  mutate(MarkDown_Total = rowSums(across(starts_with("MarkDown")), na.rm = TRUE)) %>%
  
  # 3. Create Markdown Flag
  mutate(MarkDown_Flag = if_else(MarkDown_Total > 0, 1, 0))

#############################################
## Optional: log transform to reduce skew ##
#############################################
features_clean <- features_clean %>%
  mutate(MarkDown_Log = log1p(MarkDown_Total))

###########################################
## OPTIONAL: Drop original MarkDown cols ##
###########################################
features_clean <- features_clean %>%
  select(-MarkDown1, -MarkDown2, -MarkDown3, -MarkDown4, -MarkDown5)

#########################################################
## STEP 1b: Impute CPI and Unemployment using recipes  ##
#########################################################

feature_recipe <- recipe(~., data = features_clean) %>%
  step_mutate(DecDate = decimal_date(Date)) %>%
  step_impute_bag(CPI, Unemployment,
                  impute_with = imp_vars(DecDate, Store))

imputed_features <- prep(feature_recipe) %>% juice()

###############################################
## STEP 2: Join features to train and test   ##
###############################################

train_joined <- train %>%
  left_join(imputed_features, by = c("Store", "Date"))

test_joined <- test %>%
  left_join(imputed_features, by = c("Store", "Date"))

###########################################
## Output (You now have ready modeling data)
###########################################

train_joined
test_joined




featurize <- function(df) {
  df %>%
    mutate(
      Date = as.Date(Date),
      doy = yday(Date),
      doy_rad = 2 * pi * doy/365,
      sin_doy = sin(doy_rad),
      cos_doy = cos(doy_rad),
      year = year(Date),
      week = isoweek(Date)
    )
}

train_feat <- featurize(train_joined)
test_feat  <- featurize(test_joined)

# ---------------------------
# Holiday lookup (simple)
# ---------------------------
holiday_lookup <- tribble(
  ~Date, ~HolidayName,
  "2010-02-12","SuperBowl",
  "2010-09-10","LaborDay",
  "2010-11-26","Thanksgiving",
  "2010-12-31","Christmas",
  "2011-02-11","SuperBowl",
  "2011-09-09","LaborDay",
  "2011-11-25","Thanksgiving",
  "2011-12-30","Christmas"
) %>% mutate(Date = as.Date(Date))

train_feat <- train_feat %>%
  left_join(holiday_lookup, by="Date") %>%
  mutate(HolidayName = fct_explicit_na(HolidayName, "None"))

test_feat <- test_feat %>%
  left_join(holiday_lookup, by="Date") %>%
  mutate(HolidayName = fct_explicit_na(HolidayName, "None"))


# ---------------------------
# 2) EASY LAG: last week's sales (lag 1)
# ---------------------------
train_feat <- train_feat %>%
  group_by(Store, Dept) %>%
  arrange(Date) %>%
  mutate(lag1_sales = lag(Weekly_Sales)) %>%
  ungroup()

# drop NA lag rows for modeling
train_model <- train_feat %>% filter(!is.na(lag1_sales))


# ---------------------------
# 3) Small SAMPLE of store-dept pairs (FAST!)
# ---------------------------
set.seed(444)
sample_pairs <- train_model %>% distinct(Store, Dept) %>% sample_n(3)

sample_df <- train_model %>% semi_join(sample_pairs, by=c("Store","Dept"))


# ---------------------------
# 4) FAST recipe
# ---------------------------
rec <- recipe(
  Weekly_Sales ~ Store + Dept + sin_doy + cos_doy + MarkDown_Total +
    MarkDown_Flag + CPI + Unemployment + lag1_sales + HolidayName + year + week,
  data = sample_df
) %>%
  step_mutate(Store = as.factor(Store),
              Dept  = as.factor(Dept),
              HolidayName = as.factor(HolidayName)) %>%
  step_impute_median(all_numeric(), -all_outcomes()) %>%
  step_dummy(all_nominal(), -all_outcomes()) %>%
  step_normalize(all_numeric(), -all_outcomes())


# ---------------------------
# 5) Models (small & fast)
# ---------------------------

# Random Forest (100 trees, tiny grid)
rf_spec <- rand_forest(
  mtry = tune(),
  trees = 100,
  min_n = tune()
) %>%
  set_engine("ranger") %>%
  set_mode("regression")

# XGBoost (much smaller)
xgb_spec <- boost_tree(
  trees = 300,
  tree_depth = tune(),
  learn_rate = tune(),
  mtry = tune(),
  min_n = tune()
) %>%
  set_engine("xgboost") %>%
  set_mode("regression")

# Elastic Net (very fast)
enet_spec <- linear_reg(
  penalty = tune(),
  mixture = tune()
) %>%
  set_engine("glmnet") %>%
  set_mode("regression")


# ---------------------------
# 6) Workflows
# ---------------------------
wf_rf   <- workflow() %>% add_model(rf_spec)   %>% add_recipe(rec)
wf_xgb  <- workflow() %>% add_model(xgb_spec)  %>% add_recipe(rec)
wf_enet <- workflow() %>% add_model(enet_spec) %>% add_recipe(rec)

# ---------------------------
# 7) FAST resampling: 3-fold CV
# ---------------------------
set.seed(444)
splits <- vfold_cv(sample_df, v = 3)


# ---------------------------
# 8) TINY tuning grids
# ---------------------------
rf_grid <- grid_regular(
  mtry(range = c(3,10)),
  min_n(range = c(2,10)),
  levels = 3
)

xgb_grid <- grid_latin_hypercube(
  tree_depth(range = c(3,6)),
  learn_rate(range = c(-2,-1)),
  mtry(range = c(3,10)),
  min_n(range = c(2,10)),
  size = 6
)

enet_grid <- grid_regular(
  penalty(),
  mixture(),
  levels = 4
)


# ---------------------------
# 9) TUNE (fast)
# ---------------------------
my_metrics <- metric_set(rmse)

rf_res <- tune_grid(wf_rf, resamples = splits, grid = rf_grid, metrics = my_metrics)
xgb_res <- tune_grid(wf_xgb, resamples = splits, grid = xgb_grid, metrics = my_metrics)
enet_res <- tune_grid(wf_enet, resamples = splits, grid = enet_grid, metrics = my_metrics)

# ---------------------------
# 10) Collect results
# ---------------------------
best_rf   <- show_best(rf_res, metric = "rmse", n = 1)
best_xgb  <- show_best(xgb_res, metric = "rmse", n = 1)
best_enet <- show_best(enet_res, metric = "rmse", n = 1)


tibble(
  model = c("RandomForest", "XGBoost", "ElasticNet"),
  RMSE  = c(best_rf$mean, best_xgb$mean, best_enet$mean)
)




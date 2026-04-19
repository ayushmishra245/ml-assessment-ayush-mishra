Part B: Business Case Analysis

Scenario: Promotion Effectiveness at a Fashion Retail Chain

The goal is to determine which promotion should be deployed in each store each month to maximise the number of items sold.

B1(a)

This can be formulated as a supervised machine learning regression problem.

The target variable should be `items_sold`, which means the total number of items sold for a given store in a given month under a specific promotion. This is the correct target because the business wants to maximise sales volume.

The candidate input features can include:

- Store-level features: store ID, location type (urban / semi-urban / rural), store size, monthly footfall, local competition density, customer demographic indicators
- Promotion-related features: promotion type (Flat Discount, BOGO, Free Gift with Purchase, Category-Specific Offer, Loyalty Points Bonus), promotion intensity if available, promotion duration if available
- Calendar / time features: month, year, weekend count, festival flag, holiday indicators, seasonality features
- Historical features: lagged items sold, recent average items sold, past promotion performance for the same store

This is a regression problem because `items_sold` is a numeric continuous variable. The model should predict expected sales volume for each store-month-promotion combination. Once the predicted values are available for all five promotions, the company can choose the promotion with the highest predicted `items_sold`. So the ML task is regression, while the business use case is recommendation.

B1(b)

Although the company currently measures performance using total sales revenue, `items_sold` is a more reliable target variable for this problem.

The reason is that promotions affect both the number of units sold and the effective selling price. For example, a Flat Discount may reduce revenue per unit but increase volume, while BOGO may increase units sold significantly but lower realised revenue per item. If revenue is used as the target, the model mixes together customer response and pricing effects.

This can make promotion comparisons misleading because a promotion might generate lower revenue but still be better at moving inventory and increasing unit sales.

Using `items_sold` is better because it directly matches the business question: which promotion increases product movement the most?

This illustrates an important real-world ML principle: the target variable should be aligned with the actual decision objective, not just the business KPI that is currently being tracked. In practice, the best model target is the one that best reflects the decision the business wants to make.

B1(c)

A single global model across all 50 stores may ignore the fact that stores in different locations respond differently to the same promotion.

A better approach would be a segmented modelling strategy. For example, stores can be grouped into segments such as urban, semi-urban, and rural, or into clusters based on location, store size, footfall, and customer profile. Then the company can either:

- train separate models for each segment, or
- use one global model with store-segment features and interaction terms between promotion type and store characteristics

This is better because customer behaviour, price sensitivity, competition, and promotion response can vary significantly across store types. For example, BOGO may work better in urban high-footfall stores, while Flat Discount may work better in more price-sensitive rural markets.

A segmented or interaction-aware approach would capture these differences better than one single average model.

B2(a)

The four raw tables are transactions, store attributes, promotion details, and calendar.

The final modelling dataset should be created at the grain of:

one row = one store × one month × one promotion

This is the correct grain because the business decision is to choose the best promotion for each store in each month.

I would start with the transactions table because it is likely the most granular table. I would aggregate it to monthly store-promotion level.

The most important aggregation is:

- total `items_sold` (this becomes the target variable)

Other useful aggregations before modelling can include:

- total sales revenue
- number of transactions
- average basket size
- unique customers (if available)
- average selling price per item (if available)

Next, I would join the store attributes table using `store_id`. This adds variables like location type, store size, competition density, and customer demographics.

Then I would join the promotion details table using `promotion_id` or `promotion_type`. This adds promotion type and any promotion-specific details such as discount depth or duration if available.

Finally, I would join the calendar table using date information. If I join at transaction level, I would join by date first and then aggregate to month level. If I join after aggregation, I would create a year-month key and join at monthly level. From the calendar table, I would create features like:

- number of weekends in the month
- festival flag
- holiday count
- seasonal indicators

Before modelling, the final dataset should contain the target (`items_sold`), store features, promotion features, calendar features, and if possible historical lagged sales features.

B2(b)

Before building the model, I would perform EDA to understand promotion performance, seasonality, store differences, and data quality.

1. Boxplot of `items_sold` by promotion type

I would use a boxplot to compare the distribution of `items_sold` across the five promotions.

What I would look for:
- which promotions have higher median sales volume
- which promotions have high variability
- whether any promotion creates many outliers

How it helps:
- gives an early view of promotion effectiveness
- shows whether some promotions are unstable
- helps decide if robust modelling or transformation is needed

2. Monthly time series of average `items_sold`

I would plot average `items_sold` by month over time.

What I would look for:
- seasonality
- trend over time
- festival spikes
- unusual structural changes

How it helps:
- confirms the need for time-based splitting
- supports features like month, season, festival flag
- helps detect drift or changing demand patterns

3. Comparison by store segment (location type / store size)

I would use grouped boxplots or bar charts to compare `items_sold` by:

- location type
- store size

What I would look for:
- whether urban, semi-urban, and rural stores behave differently
- whether larger or smaller stores show different sales patterns

How it helps:
- supports segmented modelling
- motivates interaction features like promotion × location type or promotion × store size

4. Correlation heatmap for numerical features

I would use a correlation heatmap for numerical variables such as footfall, competition density, and `items_sold`.

What I would look for:
- variables strongly related to `items_sold`
- multicollinearity among predictors
- whether footfall strongly drives volume

How it helps:
- helps with feature selection
- reduces redundant variables in simpler models
- supports creation of engineered features if needed

5. Pivot table / heatmap of average `items_sold` by store segment and promotion type

I would create a pivot table where rows are store segments and columns are promotion types.

What I would look for:
- whether the best promotion changes across store types
- whether some promotions consistently underperform in certain locations

How it helps:
- directly supports the business decision
- shows whether one global rule is likely to fail
- supports segmented or interaction-based modelling

6. Missing values and outlier checks

I would check missing values and use boxplots / histograms for important numerical variables.

What I would look for:
- missing footfall or competition values
- unusual spikes in `items_sold`
- possible data quality issues

How it helps:
- determines imputation strategy
- helps decide whether outlier treatment is needed
- improves model stability

B2(c)

If 80% of transactions occurred without any promotion, the data has a strong imbalance between promotion and no-promotion cases.

This can affect the model because it may learn normal no-promotion behaviour very well, but learn promotion effects less accurately. As a result:

- the model may underestimate the lift from promotions
- promotion-specific predictions may be noisy
- rare promotion types may be harder to model well

To address this, I would take the following steps:

- create a clear feature showing promotion vs no promotion
- treat “no promotion” as its own valid category
- evaluate model performance separately for no-promotion rows and promotion rows
- if possible, also check performance by individual promotion type
- if needed, use weighting or resampling only on the training data so promotion rows get enough importance
- compare predicted sales under each promotion against the no-promotion baseline

This is important because the real business decision is not just to predict sales, but to know whether a promotion performs better than doing nothing.

B3(a)

Since the data is monthly store-level data over three years, the train-test split should be time-based.

I would sort the data chronologically by month and use the earlier months for training and the most recent months for testing. A practical approach would be:

- Train = first 80% of months
- Test = last 20% of months

This mirrors the real business situation, where the model is trained on past data and used to predict future performance.

A random split is inappropriate because it can cause temporal leakage. If future months are mixed into the training set, the model may indirectly learn future seasonality, future demand patterns, or future promotion behaviour. This would make the test performance look better than it really is.

In real deployment, we never have access to future months when making current recommendations, so the evaluation must reflect that.

The main evaluation metrics I would use are:

1. RMSE

RMSE penalises larger errors more heavily.

Business interpretation:
If RMSE is high, the model sometimes makes large mistakes in predicting `items_sold`, which can lead to poor promotion recommendations for some store-months.

2. MAE

MAE measures the average absolute error in units of `items_sold`.

Business interpretation:
If MAE = 20, it means the model is off by around 20 items sold on average for each store-month.

3. R² (optional secondary metric)

R² shows how much variation in `items_sold` is explained by the model.

Business interpretation:
Useful as a secondary diagnostic metric, but less directly actionable than RMSE and MAE.

In addition to predictive accuracy, I would also track a business decision metric such as:

- how often the model picks the actual best promotion, or
- average regret (difference between the best possible promotion and the recommended promotion)

This is useful because the business ultimately cares about choosing the right promotion, not just minimizing prediction error.

B3(b)

If the model recommends Loyalty Points Bonus for Store 12 in December and Flat Discount for Store 12 in March, that does not mean the model is inconsistent. It means the store context has changed.

I would first use global feature importance to understand which variables matter most overall. Then, for these two specific predictions, I would ideally use local explanation methods such as SHAP or prediction-level contribution analysis to understand what changed between December and March.

The likely reasons for different recommendations are:

- month / seasonality effects
- festival or holiday timing
- expected footfall changes
- recent store performance
- interaction between promotion type and time
- possible changes in customer behaviour

For example:

- in December, festive shopping and repeat buying may make Loyalty Points Bonus more effective
- in March, customers may be more price-sensitive, so Flat Discount may drive higher volume

I would explain this to the marketing team in simple business language:

The model is not assigning one fixed promotion to each store. Instead, it is choosing the best promotion for that store in the current month’s context.

A simple way to communicate this would be a comparison table showing:

- month / season
- festival flag
- expected footfall
- recent sales pattern
- recommended promotion

This helps the team see that the recommendations are context-specific rather than random.

B3(c)

The trained model should be deployed as a full end-to-end pipeline that includes preprocessing, feature engineering, and the final regression model.

The pipeline should include:

- missing value handling
- encoding of categorical variables
- scaling if needed
- feature engineering such as month, weekend count, festival flag, and lagged sales features
- the final trained model

After training, I would save the full pipeline using a tool like `joblib` or `pickle`. It is important to save the entire pipeline rather than only the final model, so that the same preprocessing and transformations are applied consistently every month.

At the start of each month, I would create a scoring dataset with:

one row = one store × one candidate promotion

Since there are 50 stores and 5 promotions, this would create 250 rows each month.

Each row should include:

- current store attributes
- current month and calendar features
- latest footfall / competition inputs if updated
- lagged historical features
- the candidate promotion type

The saved model would then score all 250 rows and predict expected `items_sold` for each store-promotion combination.

For each store, the business would select the promotion with the highest predicted `items_sold`. That becomes the monthly recommendation.

After deployment, I would monitor both prediction quality and business effectiveness.

For prediction quality, I would track:

- MAE
- RMSE
- optionally R²

once actual monthly sales data becomes available.

For business effectiveness, I would track:

- actual sales under the recommended promotion
- comparison vs historical baseline
- comparison vs no-promotion baseline
- if possible, incremental lift over the current business strategy

I would also monitor data drift and concept drift by checking whether the distributions of key variables such as promotion mix, footfall, seasonality patterns, or store behaviour have changed significantly.

Retraining should be triggered if:

- MAE or RMSE worsens over multiple months
- recommendation lift declines
- feature distributions drift materially
- new stores or new promotion types are introduced
- there is a major business change

A practical operating model would be:

- score monthly
- monitor continuously
- retrain quarterly, or earlier if performance degrades

This is the most practical way to keep the model useful in production.
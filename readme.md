# American Express Campus Challenge 2025: Optimizing Offer Rankings with MAP@7

## Summary

This writeup presents our solution for the American Express Campus Challenge 2025, focusing on predicting customer click behaviour for financial offers. Our team achieved significant performance improvements through comprehensive feature engineering and advanced machine learning techniques, ultimately reaching *85% MAP@7* on validation data - representing a *15-point improvement* from baseline approaches.

*Key Achievements:*
- Processed 28+ million data points across 5 interconnected datasets
- Engineered 199 high-impact features from 366 original variables
- Handled extreme class imbalance (19:1 ratio, ~5% click rate)
- Optimized ranking performance using LambdaRank objective

---

## Problem Statement

### Competition Overview
The American Express Campus Challenge 2025 was structured as a multi-stage competition with three rounds:
1. *Round 1*: Crossword submission (qualification)
2. *Round 2*: Offer recommendation problem statement submission
3. *Round 3*: Deck submission and presentation

### Core Challenge
*Objective*: Predict the probability that a customer will click on a given offer on a particular day, given that the customer has seen the offering.

*Business Impact*: The end objective was to show the most relevant offers in top ranks to increase customer clicks and overall engagement with the offers.

### Evaluation Metric
The competition used *MAP@7 (Mean Average Precision at 7)* as the primary evaluation metric. MAP@7 measures how well offers are rank-ordered, assigning higher weights to true positives based on their actual rank. A click correctly captured at rank 1 receives higher weight compared to rank 2.

### Data Architecture
The competition provided five datasets with varying scales:

| Dataset | Rows | Columns | Purpose |
|---------|------|---------|---------|
| *Training Data* | 770,164 | 372 | Historical customer-offer interactions with labels |
| *Test Data* | 369,301 | 371 | Evaluation dataset for predictions |
| *Events Data* | 21,457,473 | 5 | Customer interaction history and patterns |
| *Transaction Data* | 6,339,465 | 9 | Customer spending behavior analysis |
| *Offer Metadata* | 4,164 | 12 | Offer characteristics and attributes |

---

## Initial Approaches and Baseline Models

### First Iteration: Baseline Model (MAP@7: 40% (on test data))
Our initial approach focused on understanding the core problem structure:

*Data Exploration:*
- Analyzed the extreme class imbalance (click:no-click ratio of 1:19)
- Identified 366 pre-engineered features in the training data
- Discovered temporal patterns in customer behavior

*Baseline Model:*
- Algorithm: LightGBM with default parameters
- Features: Used only the original 366 features from training data
- No additional dataset integration
- Result: *~40% MAP@7* on validation set

*Key Insights from Baseline:*
- Temporal features showed strong predictive power
- Customer-level aggregations were highly informative
- Raw offer characteristics had limited predictive value without contextualization

### Second Iteration: Feature Engineering (MAP@7: 65%)
*Improvements Made:*
1. *Interaction Features*: Created customer-offer interaction terms
2. *Customer-Level Aggregations*: Built mean and max statistics per customer
3. *Basic Temporal Features*: Added recency and time-based features
4. *Initial Events Data Integration*: Merged click patterns from events dataset

*Feature Categories Added:*
- f132_best_day_ctr: Interaction between customer performance and optimal timing
- mean_f132_per_id2: Customer-level CTR aggregations
- time_since_last_event: Temporal recency features

This iteration demonstrated the importance of feature engineering, yielding an *8-point improvement* in MAP@7.

---

## Advanced Feature Engineering with Additional Datasets

### Comprehensive Data Integration Strategy

Our breakthrough came from systematically leveraging all available datasets to create sophisticated behavioral and contextual features.

#### Events Data Integration
*Dataset Details:*
- 21.4M rows tracking customer interactions
- Fields: Customer ID, Offer ID, Placement ID, Impression Timestamp, Click Timestamp

*Key Features Engineered:*
python
# Temporal behavior patterns
time_since_last_event = current_timestamp - last_interaction_timestamp
click_velocity = clicks_per_hour_in_recent_window
engagement_consistency = std_deviation_of_interaction_intervals

# Customer engagement states
customer_lifecycle_stage = active|declining|dormant_classification
interaction_frequency = rolling_average_interactions_per_day


#### Transaction Data Integration
*Dataset Details:*
- 6.3M transaction records
- Fields: Customer ID, Amount, Product ID, Transaction Type, Date/Time, Industry Codes

*Advanced Feature Engineering:*
python
# Spending behavior analysis
transaction_velocity_12h = transaction_count_in_last_12_hours
spending_pattern_consistency = coefficient_of_variation_in_amounts
industry_affinity_score = spending_concentration_by_industry

# Temporal spending patterns
hour_of_day_spending_preference = cyclical_encoding_of_transaction_hours
day_of_week_spending_pattern = cyclical_encoding_of_transaction_days
seasonal_spending_trends = month_based_cyclical_features


#### Offer Metadata Integration
*Dataset Details:*
- 4,164 offers with characteristics
- Fields: Offer ID, Name, Redemption Frequency, Discount Rate, Industry Code, Brand, Timeline

*Sophisticated Offer Features:*
python
# Competitive intelligence
offers_targeting_same_industry = competition_density_analysis
market_opportunity_score = market_size / competition_ratio
industry_fit_score = customer_industry_alignment_with_offer

# Offer performance contextualization
offer_popularity_percentile = relative_offer_performance_ranking
redemption_rate_vs_category_median = comparative_performance_metrics


### Feature Engineering Pipeline Architecture

*Stage 1: Data Preprocessing (494 → 461 features)*
- Removed 33 features with >95% missing values
- Applied safe missing value imputation using medians and modes
- Handled encoded string features appropriately

*Stage 2: Feature Importance Calculation*
- Applied LightGBM's "gain" metric to rank 461 features
- Identified top contributors to loss reduction
- Created baseline feature ranking

*Stage 3: Advanced Selection Techniques*
- *Correlation Filtering*: Removed highly correlated features (>0.95)
- *Recursive Feature Elimination (RFE)*: Selected top 200 features
- *Manual Exclusion*: Removed non-predictive identifier columns
- *SHAP Values*: Validated feature importance through explainability

*Final Result: 199 Optimized Features*

### Top 10 Most Important Features

| Rank | Feature | Importance | Category |
|------|---------|------------|----------|
| 1 | time_since_last_event | 46.9% | Temporal |
| 2 | time_since_prev_txn_hours | 18.2% | Temporal |
| 3 | quick_click_rate_weighted_by_overall_ctr | 4.4% | Behavioral |
| 4 | ctr_vs_median | 2.1% | Performance |
| 5 | f210 | 1.4% | Original |
| 6 | competitive_advantage_score | 0.98% | Market Intelligence |
| 7 | performance_ceiling | 0.89% | Behavioral |
| 8 | f314 | 0.69% | Original |
| 9 | zscore_manhattan | 0.69% | Statistical |
| 10 | recency | 0.62% | Temporal |

*Key Insight: Temporal features dominated the model, accounting for **66.5% of total feature importance*, highlighting the critical role of timing in customer engagement prediction.

---

## Final Model Architecture and Implementation

### Model Selection Process

*Algorithms Evaluated:*
1. *LightGBM* (Selected)
2. *XGBoost* (Tested)
3. *CatBoost* (Tested)
4. *Neural Networks* (TabNet, SAINT - computational constraints prevented full implementation)
5. *Ensemble Methods* (Tested but LightGBM proved most efficient)

### LightGBM Configuration

*Core Architecture:*
- *Objective*: lambdarank - Optimizes pairwise ranking loss specifically for MAP@7
- *Leaf-wise Tree Growth*: Efficient tree construction for large datasets
- *GPU Acceleration*: Enabled for processing 28M+ data points

*Optimized Hyperparameters:*
python
lgb_params = {
    'objective': 'lambdarank',
    'num_leaves': 50,           # Controls tree complexity
    'max_depth': 6,             # Limits depth to reduce overfitting  
    'learning_rate': 0.03,      # Conservative learning for stability
    'scale_pos_weight': 18.25,  # Handles 19:1 class imbalance
    'feature_fraction': 0.8,    # Feature subsampling for regularization
    'bagging_fraction': 0.8,    # Row subsampling for robustness
    'gpu_use_dp': True          # GPU acceleration
}


### Class Imbalance Handling Strategy

*Challenge*: Extreme imbalance with click:no-click ratio of 1:19 (~5% positive class)

*Solutions Tested:*
1. *Downsampling*: Attempted 1:8 ratio using MiniBatchKMeans clustering - discarded due to negligible MAP@7 improvement
2. *Scale Position Weight*: Applied weight of 18.25 to positive class - selected approach
3. *Oversampling*: Avoided due to dataset size (770K rows) and overfitting concerns

### Model Training Process

*Cross-Validation Strategy:*
- Temporal splits to prevent data leakage
- Customer-grouped validation to ensure generalization
- MAP@7 optimization throughout training process

*Training Pipeline:*
python
# Feature preparation with temporal encoding
cyclical_encode(df, 'hour', 24)      # Hour of day patterns
cyclical_encode(df, 'day_of_week', 7) # Weekly patterns  
cyclical_encode(df, 'month', 12)     # Seasonal patterns

# Customer clustering for behavioral segmentation
kmeans_clustering(features=['f132', 'best_day_ctr'], n_clusters=10)

# LambdaRank training with MAP@7 optimization
model.fit(X_train, y_train, group=customer_groups, eval_metric='map')


---

## Results and Performance Analysis

### Model Performance Evolution

| Iteration | Approach | Validation MAP@7 | Improvement |
|-----------|----------|------------------|-------------|
| *Baseline* | Original features only | *45%* | - |
| *Feature Engineering* | + Temporal & interaction features | *60%* | *+8 points* |
| *Full Integration* | + All additional datasets | *76%* | *+7 points* |

### Secondary Metrics

*Supporting Performance Indicators:*
- *AUC*: 96% - Demonstrates strong predictive power across all thresholds
- *Precision/Recall*: Optimized for ranking rather than binary classification
- *F1-Score*: Used for threshold optimization in post-processing

### Key Model Insights

*1. Temporal Dominance (66.5% importance)*
- Customer engagement timing patterns were the strongest predictors
- Time intervals between interactions revealed behavioral signatures
- Cyclical patterns (hour, day, season) captured systematic preferences

*2. Customer Memory Effects*
- Past behavioral patterns strongly predicted future clicks
- Rolling aggregations and trend features provided predictive power
- Customer lifecycle stages influenced engagement probability

*3. Contextual Intelligence*
- Market competition analysis improved offer ranking
- Industry affinity scoring enhanced personalization
- Behavioral clustering revealed distinct customer segments

### Feature Engineering Impact Analysis

*Most Impactful Feature Categories:*

1. *Temporal Features (66.5%)*: Time-based patterns and recency
2. *Behavioral Aggregations (15.2%)*: Customer-level statistics
3. *Market Intelligence (8.1%)*: Competition and opportunity analysis  
4. *Statistical Transformations (5.3%)*: Z-scores and distributions
5. *Cyclical Encodings (4.9%)*: Time-of-day and seasonal patterns

---

## Technical Implementation Details

### Computational Challenges and Solutions

*Memory Management:*
- *Challenge*: Processing 28M+ data points efficiently
- *Solution*: Batch processing with dynamic sizing (50K records/batch)
- *Optimization*: Lazy loading strategies reduced memory overhead by 60%

*Parallel Processing:*
- *Customer-level Parallelization*: Independent processing of customer segments
- *Feature-wise Distribution*: Expensive features computed independently
- *GPU Acceleration*: LightGBM GPU training for scalability

### Code Architecture

*Feature Engineering Pipeline:*
python
def create_temporal_features(df, events_df, transactions_df):
    """
    Comprehensive temporal feature engineering
    """
    # Time since last interaction
    df['time_since_last_event'] = compute_time_gaps(df, events_df)
    
    # Transaction velocity patterns  
    df['transaction_velocity_12h'] = compute_transaction_frequency(
        df, transactions_df, window='12H'
    )
    
    # Cyclical time encodings
    df = add_cyclical_features(df, ['hour', 'day_of_week', 'month'])
    
    return df

def create_behavioral_features(df, events_df):
    """
    Customer behavior pattern analysis
    """
    # Engagement consistency
    df['engagement_consistency'] = compute_interaction_consistency(df, events_df)
    
    # Click velocity trends
    df['click_acceleration'] = compute_click_velocity_trends(df, events_df)
    
    return df


### Production Considerations

*Model Deployment Readiness:*
- Feature pipeline designed for real-time inference
- Efficient memory usage patterns
- Modular architecture for easy updates and maintenance

---

## Lessons Learned and Future Improvements

### What Worked Well

1. *Temporal Feature Engineering*: The 46.9% importance of time-based features validated our focus on customer timing patterns
2. *Multi-Dataset Integration*: Each additional dataset contributed meaningful signal
3. *LambdaRank Objective*: Direct MAP@7 optimization proved more effective than binary classification approaches
4. *Comprehensive Feature Selection*: Multi-stage selection process optimized model performance

### Areas for Enhancement

*1. Advanced Ensemble Methods*
- *Multi-Level Stacking*: Level 1 with LightGBM, XGBoost, CatBoost; Level 2 with neural network meta-learner
- *Diversified Hyperparameters*: Multiple LightGBM models with varied configurations

*2. Graph Neural Networks*
- *Network Architecture*: Customers, offers, merchants, industries as nodes
- *Relationship Modeling*: Capture collaborative filtering patterns missing from tabular models
- *Edge Features*: Interaction similarities and co-occurrence patterns

*3. Transformer-Based Architecture*
- *FT-Transformer*: Purpose-built for mixed numerical/categorical features
- *Temporal Self-Attention*: Capture long-range customer behavior dependencies
- *Dynamic Embeddings*: Learned representations for customers, offers, merchants

*4. Advanced Feature Engineering*
- *Customer Journey States*: New → Active → Declining → Dormant with transition probabilities
- *Counterfactual Features*: Model what didn't happen to understand what did
- *Alternative Offer Embeddings*: Features representing rejected offers

### Computational Scaling

*Future Infrastructure Improvements:*
- *Distributed Computing*: Apache Airflow/Kubeflow for pipeline orchestration
- *Resource Optimization*: Strategic garbage collection and memory management
- *Parallel Feature Engineering*: Map-Reduce patterns for large-scale aggregations

---

## Business Impact and Applications

### Real-World Applications

*Similar Industry Use Cases:*
- *Netflix*: Content ranking systems using collaborative filtering and behavioral analysis
- *H&M*: Fashion recommendation systems with transaction data and product metadata
- *Amazon*: Product recommendation engines with customer behavior analysis

### Scalability Considerations

*Production Deployment:*
- Model can process 369K+ customer-offer pairs efficiently
- Feature pipeline designed for real-time inference
- Modular architecture allows for easy updates and A/B testing

### Business Value

*Key Business Metrics Improved:*
- *Customer Engagement*: More relevant offer rankings increase click-through rates
- *Revenue Optimization*: Better targeting reduces marketing waste
- *Customer Experience*: Personalized recommendations improve satisfaction
- *Operational Efficiency*: Automated ranking reduces manual curation needs

---

## Conclusion

Our solution for the American Express Campus Challenge 2025 demonstrates the power of comprehensive feature engineering and advanced machine learning techniques in solving complex ranking problems. By achieving *76% MAP@7* through systematic integration of multiple datasets and sophisticated temporal modeling,, we created a robust offer recommendation system that could significantly impact customer engagement in real-world applications.

*Key Success Factors:*
1. *Temporal Intelligence*: Understanding that timing drives 66.5% of prediction power
2. *Multi-Source Integration*: Leveraging all available data sources for comprehensive customer understanding  
3. *Advanced Feature Engineering*: Creating 199 optimized features from 366 original variables
4. *Ranking-Optimized Modeling*: Using LambdaRank objective for direct MAP@7 optimization

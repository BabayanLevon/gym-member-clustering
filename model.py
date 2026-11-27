import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

members = pd.read_csv("gym_members.csv")

print("Total rows:", members.shape[0])
print("Total columns:", members.shape[1])
print("Column names:", list(members.columns))
print("Average monthly_extras_spend:", members["monthly_extras_spend"].mean())

train_members, test_members = train_test_split(
    members,
    test_size=0.30,
    random_state=42,
)

print("Training members:", len(train_members))
print("Testing members:", len(test_members))

features = [
    "age",
    "visits_per_month",
    "avg_visit_minutes",
    "classes_per_month",
    "months_member",
    "monthly_extras_spend",
]

train_features = train_members[features]
test_features = test_members[features]

print("Selected features:", list(train_features.columns))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_features)
X_test_scaled = scaler.transform(test_features)

results = []
final_model = None

for k in range(1, 9):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    model.fit(X_train_scaled)

    if k == 4:
        final_model = model

    training_spread = model.inertia_

    test_labels = model.predict(X_test_scaled)
    assigned_centers = model.cluster_centers_[test_labels]
    test_spread = np.sum((X_test_scaled - assigned_centers) ** 2)

    results.append((k, training_spread, test_spread))

print()
print(f"{'k':>2}  {'Training spread':>16}  {'Test spread':>12}")
for k, training_spread, test_spread in results:
    print(f"{k:>2}  {training_spread:16.2f}  {test_spread:12.2f}")

print()
print("Decrease between consecutive values of k:")
for previous, current in zip(results, results[1:]):
    training_decrease = previous[1] - current[1]
    test_decrease = previous[2] - current[2]
    print(
        f"k={previous[0]} to k={current[0]}: "
        f"training spread decreases by {training_decrease:.2f}, "
        f"test spread decreases by {test_decrease:.2f}"
    )

ks = [k for k, _, _ in results]
training_spreads = [training_spread for _, training_spread, _ in results]
test_spreads = [test_spread for _, _, test_spread in results]

plt.figure(figsize=(8, 5))
plt.plot(ks, training_spreads, marker="o", label="Training spread")
plt.plot(ks, test_spreads, marker="o", label="Test spread")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Spread (sum of squared distances)")
plt.title("Elbow chart: training spread and test spread")
plt.xticks(ks)
plt.legend()
plt.tight_layout()
plt.savefig("elbow_plot.png")
plt.close()

all_features = members[features]
all_scaled = scaler.transform(all_features)
all_labels = final_model.predict(all_scaled)

print()
print("Members in each cluster:")
for cluster in range(4):
    count = int(np.sum(all_labels == cluster))
    print(f"Cluster {cluster}: {count}")

centers_original = scaler.inverse_transform(final_model.cluster_centers_)

print()
print("Cluster centers in original units:")
print(
    f"{'Cluster':>7}  {'age':>6}  {'visits_per_month':>17}  "
    f"{'avg_visit_minutes':>18}  {'classes_per_month':>18}  "
    f"{'months_member':>14}  {'monthly_extras_spend':>21}"
)
for cluster, center in enumerate(centers_original):
    print(
        f"{cluster:7d}  {center[0]:6.1f}  {center[1]:17.1f}  "
        f"{center[2]:18.1f}  {center[3]:18.1f}  "
        f"{center[4]:14.1f}  {center[5]:21.1f}"
    )

print()
print("Monthly extras spend within each cluster:")
extras_spend = members["monthly_extras_spend"].to_numpy()
for cluster in range(4):
    cluster_spend = extras_spend[all_labels == cluster]
    under_20 = int(np.sum(cluster_spend < 20))
    at_least_20 = int(np.sum(cluster_spend >= 20))
    print(
        f"Cluster {cluster}: {under_20} spend less than $20, "
        f"{at_least_20} spend $20 or more"
    )

test_spread_k1 = results[0][2]
test_spread_k4 = results[3][2]
percent_reduction = (test_spread_k1 - test_spread_k4) / test_spread_k1 * 100

print()
print(f"k=1 test spread: {test_spread_k1:.2f}")
print(f"k=4 test spread: {test_spread_k4:.2f}")
print(f"Percentage reduction: {percent_reduction:.2f}%")

cluster_names = {
    0: "Casual Members",
    1: "Longtime Members",
    2: "Regular Gym-Goers",
    3: "Classes & Extras Members",
}
credit_clusters = {0}


def recommend_offer(member_features):
    member_row = pd.DataFrame([member_features], columns=features)
    scaled_member = scaler.transform(member_row)
    cluster = int(final_model.predict(scaled_member)[0])
    cluster_name = cluster_names[cluster]
    gets_credit = cluster in credit_clusters
    return cluster, cluster_name, gets_credit


new_member = [30, 4, 42, 1, 5, 10]
new_cluster, new_cluster_name, new_member_gets_credit = recommend_offer(new_member)

print()
print(f"New member cluster: {new_cluster}")
print(f"New member group: {new_cluster_name}")
if new_member_gets_credit:
    print("New member credit decision: receives the $10 credit")
else:
    print("New member credit decision: does not receive the $10 credit")

print()
print("Credit policy:")
for cluster in range(4):
    if cluster in credit_clusters:
        decision = "receives the $10 credit"
    else:
        decision = "does not receive the $10 credit"
    print(f"Cluster {cluster} ({cluster_names[cluster]}): {decision}")


def member_net_value(monthly_extras_spend, receives_credit):
    if not receives_credit:
        return 0
    if monthly_extras_spend < 20:
        return 5
    return -10


baseline_monthly_net = 0
v1_monthly_net = 0
baseline_credits = 0
v1_credits = 0
cluster_member_count = {0: 0, 1: 0, 2: 0, 3: 0}
cluster_below_20 = {0: 0, 1: 0, 2: 0, 3: 0}
cluster_at_least_20 = {0: 0, 1: 0, 2: 0, 3: 0}
cluster_v1_net = {0: 0, 1: 0, 2: 0, 3: 0}

for cluster, spend in zip(all_labels, extras_spend):
    cluster = int(cluster)
    cluster_member_count[cluster] += 1
    if spend < 20:
        cluster_below_20[cluster] += 1
    else:
        cluster_at_least_20[cluster] += 1

    baseline_monthly_net += member_net_value(spend, True)
    baseline_credits += 1

    receives_credit = cluster in credit_clusters
    v1_value = member_net_value(spend, receives_credit)
    v1_monthly_net += v1_value
    cluster_v1_net[cluster] += v1_value
    if receives_credit:
        v1_credits += 1

monthly_improvement = v1_monthly_net - baseline_monthly_net
estimated_annual_improvement = monthly_improvement * 12


def format_dollars(amount):
    if amount < 0:
        return f"-${abs(amount)}"
    return f"${amount}"


print()
print(f"Baseline monthly net: {format_dollars(baseline_monthly_net)}")
print(f"v1 monthly net: {format_dollars(v1_monthly_net)}")
print(f"Improvement from baseline to v1: {format_dollars(monthly_improvement)}")

print()
print("v1 value by cluster:")
for cluster in range(4):
    if cluster in credit_clusters:
        credit_decision = "receives the $10 credit"
    else:
        credit_decision = "does not receive the $10 credit"
    print(
        f"Cluster {cluster} ({cluster_names[cluster]}): "
        f"{cluster_member_count[cluster]} members, "
        f"{cluster_below_20[cluster]} spend below $20, "
        f"{cluster_at_least_20[cluster]} spend $20 or more, "
        f"{credit_decision}, "
        f"v1 monthly net {format_dollars(cluster_v1_net[cluster])}"
    )

print()
print(f"Credits given under baseline: {baseline_credits}")
print(f"Credits given under v1: {v1_credits}")
print()
print(
    f"Estimated annual improvement: {format_dollars(estimated_annual_improvement)} "
    "(estimate assuming the same monthly results)"
)

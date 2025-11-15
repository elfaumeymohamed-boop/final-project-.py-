import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def main():
    # تحميل البيانات
    df = pd.read_csv("housing.csv")

    # طباعة سريعة لفهم البيانات
    print("shape:", df.shape)
    print(df.columns.tolist())
    print("missing:\n", df.isnull().sum())

    # تعويض القيم المفقودة في total_bedrooms بالوسيط
    df['total_bedrooms'].fillna(df['total_bedrooms'].median(), inplace=True)

    # ميزة بسيطة للتوضيح
    df['rooms_per_household'] = df['total_rooms'] / df['households']

    # اختيار خصائص بسيطة وسهلة الشرح
    features = ['median_income', 'housing_median_age', 'rooms_per_household']
    X = df[features]
    y = df['median_house_value']

    # تقسيم البيانات
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # نموذج بسيط: Linear Regression
    model = LinearRegression()
    model.fit(X_train, y_train)

    # تقييم
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"Simple model RMSE: {rmse:.2f}")
    print(f"Simple model R2: {r2:.3f}")

    # حفظ نتائج وصورة للمقارنة
    out_dir = 'outputs'
    os.makedirs(out_dir, exist_ok=True)
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, s=10, alpha=0.5)
    mn = min(y_test.min(), y_pred.min())
    mx = max(y_test.max(), y_pred.max())
    plt.plot([mn, mx], [mn, mx], 'r--')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted (Simple Linear)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'simple_pred_vs_actual.png'))
    plt.close()

    # حفظ المقاييس في ملف نصي بسيط
    with open(os.path.join(out_dir, 'simple_metrics.txt'), 'w') as f:
        f.write(f"rmse: {rmse:.4f}\n")
        f.write(f"r2: {r2:.6f}\n")

    print('Saved outputs in', out_dir)


if __name__ == '__main__':
    main()

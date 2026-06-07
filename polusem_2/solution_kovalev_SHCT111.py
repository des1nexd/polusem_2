# solution_ivanov_123.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os
import glob

warnings.filterwarnings('ignore')

os.makedirs('output/plots', exist_ok=True)

class SoSAnomalyDetector:
    def __init__(self, df):
        self.df_original = df.copy()
        self.df = df.copy()
        self.anomaly_pairs = set()
        self.anomaly_reasons = []
        self.df_filtered = None
        self.brand_delivery_col = 'CategoryNameDelivery' if 'CategoryNameDelivery' in self.df.columns else 'CategoryDelivery'
        
    def prepare_data(self):
        """Подготовка данных с обработкой пустых значений"""
        print("  - Фильтрация данных...")
        print(f"    Используем колонку категории: '{self.brand_delivery_col}'")
        
        # Заменяем пустые строки на NaN для корректной фильтрации
        if self.brand_delivery_col in self.df.columns:
            self.df[self.brand_delivery_col] = self.df[self.brand_delivery_col].replace('', np.nan)
        
        # Фильтруем строки: BrandinDelivery == 1 и непустая категория
        # Обрабатываем случай, когда BrandinDelivery может быть float (1.0) или int (1)
        mask = (self.df['BrandinDelivery'] == 1) | (self.df['BrandinDelivery'] == 1.0)
        if self.brand_delivery_col in self.df.columns:
            mask = mask & (self.df[self.brand_delivery_col].notna())
        
        self.df_filtered = self.df[mask].copy()
        
        # Преобразуем вес в число, заменяем некорректные значения на 0
        self.df_filtered['Weight'] = pd.to_numeric(self.df_filtered['Weight'], errors='coerce').fillna(0)
        
        # Убираем строки с нулевым или пустым весом
        self.df_filtered = self.df_filtered[self.df_filtered['Weight'] > 0]
        
        # Убираем строки с пустым BrandID
        if 'BrandID' in self.df_filtered.columns:
            self.df_filtered = self.df_filtered[self.df_filtered['BrandID'].notna()]
            self.df_filtered = self.df_filtered[self.df_filtered['BrandID'] != '']
        
        print(f"    Отфильтровано строк: {len(self.df_filtered)}")
        
    def compute_daily_ots(self):
        """Расчет daily_ots с обработкой пустых значений"""
        print("  - Расчет daily_ots...")
        
        if self.df_filtered is None or len(self.df_filtered) == 0:
            return pd.DataFrame()
        
        # Проверяем наличие всех необходимых колонок
        required_cols = ['SubjectID', 'researchdate', self.brand_delivery_col, 'BrandID', 'Weight']
        missing_cols = [col for col in required_cols if col not in self.df_filtered.columns]
        if missing_cols:
            print(f"    ВНИМАНИЕ: Отсутствуют колонки: {missing_cols}")
            return pd.DataFrame()
        
        # Убираем пустые значения в ключевых колонках
        self.df_filtered = self.df_filtered.dropna(subset=['SubjectID', 'researchdate', 'BrandID'])
        
        group_cols = ['SubjectID', 'researchdate', self.brand_delivery_col, 'BrandID', 'Weight']
        
        count_df = self.df_filtered.groupby(group_cols).size().reset_index(name='count_rows')
        count_df['daily_ots'] = count_df['Weight'] * count_df['count_rows']
        
        # Убираем возможные бесконечные значения
        count_df = count_df.replace([np.inf, -np.inf], 0)
        count_df = count_df.dropna(subset=['daily_ots'])
        
        print(f"    Уникальных комбинаций: {len(count_df)}")
        
        return count_df
    
    def detect_anomalies(self, daily_ots_df):
        """Обнаружение аномалий с обработкой пустых и вырожденных случаев"""
        print("  - Поиск аномалий...")
        anomalies = []
        
        if len(daily_ots_df) == 0:
            return pd.DataFrame()
        
        # Проверяем необходимые колонки
        required_cols = ['researchdate', 'BrandID', self.brand_delivery_col]
        missing_cols = [col for col in required_cols if col not in daily_ots_df.columns]
        if missing_cols:
            print(f"    ВНИМАНИЕ: Отсутствуют колонки для группировки: {missing_cols}")
            return pd.DataFrame()
        
        # Группируем по дню, бренду, категории
        grouped = daily_ots_df.groupby(required_cols)
        
        processed_groups = 0
        anomaly_groups = 0
        
        for (date, brand_id, category), group in grouped:
            processed_groups += 1
            
            # Пропускаем группы с слишком маленьким количеством данных
            if len(group) < 3:
                continue
            
            # Проверяем, что все значения daily_ots конечные и не пустые
            group = group.dropna(subset=['daily_ots'])
            group = group[~group['daily_ots'].isin([np.inf, -np.inf])]
            
            if len(group) < 2:
                continue
            
            # Сбрасываем индекс для безопасной работы
            group = group.reset_index(drop=True)
            ots_values = group['daily_ots'].values
            
            # Если все значения одинаковые, пропускаем
            if np.all(ots_values == ots_values[0]):
                continue
            
            # Используем модифицированный Z-score
            median_val = np.median(ots_values)
            mad = np.median(np.abs(ots_values - median_val))
            
            if mad == 0:
                continue
                
            # Модифицированный Z-score
            mod_z_scores = 0.6745 * (ots_values - median_val) / mad
            
            # Порог: 3.5 для малых выборок, 3.0 для больших
            threshold_z = 3.5 if len(group) < 30 else 3.0
            
            # Доля в бренде за день (защита от деления на ноль)
            total_brand_day = group['daily_ots'].sum()
            if total_brand_day > 0:
                contributions = group['daily_ots'] / total_brand_day
            else:
                contributions = np.zeros(len(group))
            
            # Аномалия: Z-score > порога ИЛИ доля > 25% ИЛИ запросов > 10
            is_anomaly = (np.abs(mod_z_scores) > threshold_z) | (contributions > 0.25)
            
            if 'count_rows' in group.columns:
                count_rows_vals = group['count_rows'].fillna(0).values
                is_anomaly = is_anomaly | (count_rows_vals > 10)
            
            if is_anomaly.any():
                anomaly_groups += 1
                
                for i in range(len(group)):
                    if is_anomaly[i]:
                        row = group.iloc[i]
                        
                        anomalies.append({
                            'SubjectID': row['SubjectID'],
                            'researchdate': row['researchdate'],
                            'BrandID': row['BrandID'] if pd.notna(row['BrandID']) else 'Unknown',
                            'CategoryDelivery': row[self.brand_delivery_col] if pd.notna(row[self.brand_delivery_col]) else 'Unknown',
                            'daily_ots': float(row['daily_ots']),
                            'count_requests': int(row.get('count_rows', 0)) if pd.notna(row.get('count_rows', 0)) else 0,
                            'z_score': float(mod_z_scores[i]),
                            'contribution': float(contributions[i]),
                            'threshold_z': threshold_z,
                            'reason': f"z_score={mod_z_scores[i]:.2f} > {threshold_z}, contribution={contributions[i]:.1%}"
                        })
        
        print(f"    Обработано групп: {processed_groups}, с аномалиями: {anomaly_groups}")
        
        if len(anomalies) == 0:
            return pd.DataFrame()
        
        return pd.DataFrame(anomalies)
    
    def run(self):
        """Основной метод"""
        print("=== Запуск алгоритма обнаружения аномалий ===\n")
        
        print("Шаг 1: Подготовка данных")
        self.prepare_data()
        
        if self.df_filtered is None or len(self.df_filtered) == 0:
            print("Нет данных после фильтрации!")
            return pd.DataFrame(), pd.DataFrame()
        
        print("\nШаг 2: Расчет daily_ots")
        daily_ots_df = self.compute_daily_ots()
        
        if len(daily_ots_df) == 0:
            print("Нет данных для расчета daily_ots!")
            return pd.DataFrame(), pd.DataFrame()
        
        print("\nШаг 3: Поиск аномалий")
        anomalies_df = self.detect_anomalies(daily_ots_df)
        
        print("\nШаг 4: Формирование результатов")
        for _, row in anomalies_df.iterrows():
            self.anomaly_pairs.add((row['SubjectID'], row['researchdate']))
            self.anomaly_reasons.append(row.to_dict())
        
        anomalies_clean = pd.DataFrame(list(self.anomaly_pairs), columns=['SubjectID', 'researchdate'])
        
        # Правильный расчет статистики
        total_respondent_days = self.df[['SubjectID', 'researchdate']].drop_duplicates().shape[0]
        
        print(f"\n=== РЕЗУЛЬТАТЫ ===")
        print(f"Найдено аномалий (бренд-день): {len(anomalies_df)}")
        print(f"Уникальных пар (респондент-день) для удаления: {len(anomalies_clean)}")
        print(f"Всего уникальных пар (респондент-день) в данных: {total_respondent_days}")
        
        if total_respondent_days > 0:
            removal_percentage = len(anomalies_clean) / total_respondent_days * 100
            print(f"Доля удаляемых пар: {removal_percentage:.2f}%")
        
        return anomalies_clean, pd.DataFrame(self.anomaly_reasons)


# ============ ФУНКЦИИ ДЛЯ ГРАФИКОВ (с обработкой пустых значений) ============

def plot_total_ots_before_after(df_original, df_cleaned, output_path='output/plots/total_ots_before_after.png'):
    """График изменения общего OTS"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Убираем пустые значения
    df_original_clean = df_original.dropna(subset=['researchdate', 'Weight'])
    df_cleaned_clean = df_cleaned.dropna(subset=['researchdate', 'Weight'])
    
    original_daily = df_original_clean.groupby('researchdate')['Weight'].sum()
    cleaned_daily = df_cleaned_clean.groupby('researchdate')['Weight'].sum()
    
    dates = sorted(original_daily.index)
    ax.plot(dates, original_daily.values, label='До очистки', marker='o', alpha=0.7)
    ax.plot(dates, cleaned_daily.values, label='После очистки', marker='s', alpha=0.7)
    
    ax.set_xlabel('Дата')
    ax.set_ylabel('Суммарный OTS')
    ax.set_title('Изменение общего OTS по дням до и после очистки')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Сохранен график: {output_path}")


def plot_category_ots_change(df_original, df_cleaned, category_col, output_path='output/plots/category_ots_change.png'):
    """Гистограмма изменения OTS по категориям"""
    if category_col not in df_original.columns:
        print(f"  Колонка {category_col} не найдена, пропускаем график")
        return
    
    # Убираем пустые категории
    df_original_valid = df_original[(df_original['BrandinDelivery'] == 1) & df_original[category_col].notna()]
    df_cleaned_valid = df_cleaned[(df_cleaned['BrandinDelivery'] == 1) & df_cleaned[category_col].notna()]
    
    # Агрегируем вес по категориям
    original_category = df_original_valid.groupby(category_col)['Weight'].sum()
    cleaned_category = df_cleaned_valid.groupby(category_col)['Weight'].sum()
    
    # Находим общие категории
    common_cats = set(original_category.index) & set(cleaned_category.index)
    if not common_cats:
        print("  Нет общих категорий для сравнения")
        return
    
    # Вычисляем процент изменения
    change_data = []
    for cat in common_cats:
        orig_val = original_category[cat]
        clean_val = cleaned_category[cat]
        
        if pd.notna(orig_val) and pd.notna(clean_val) and orig_val > 0:
            pct_change = (clean_val - orig_val) / orig_val * 100
            change_data.append((str(cat), pct_change))
    
    if not change_data:
        print("  Нет данных для графика категорий")
        return
    
    change_pct = pd.DataFrame(change_data, columns=['category', 'change']).set_index('category')
    change_pct = change_pct.sort_values('change')
    
    # Берем топ-15 категорий
    if len(change_pct) > 15:
        change_pct = change_pct.head(15)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ['red' if x < 0 else 'green' for x in change_pct['change'].values]
    
    ax.barh(range(len(change_pct)), change_pct['change'].values, color=colors, alpha=0.7)
    ax.set_yticks(range(len(change_pct)))
    ax.set_yticklabels(change_pct.index, fontsize=8)
    ax.set_xlabel('Изменение OTS (%)')
    ax.set_title('Изменение OTS по категориям после очистки')
    ax.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Сохранен график: {output_path}")


def plot_daily_anomaly_count(anomalies_clean, output_path='output/plots/daily_anomaly_count.png'):
    """Гистограмма количества аномальных респондентов по дням (читаемые подписи)"""
    if len(anomalies_clean) == 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.text(0.5, 0.5, 'Нет аномалий для отображения', ha='center', va='center', fontsize=14)
        ax.set_title('Количество аномальных респондентов по дням')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        return
    
    # Убираем пустые даты
    anomalies_clean = anomalies_clean.dropna(subset=['researchdate'])
    daily_counts = anomalies_clean.groupby('researchdate').size()
    
    # Сортируем по дате
    daily_counts = daily_counts.sort_index()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Рисуем столбцы
    ax.bar(daily_counts.index, daily_counts.values, color='coral', alpha=0.7, width=0.8)
    
    # Настройка подписей оси X
    n_dates = len(daily_counts)
    
    if n_dates <= 10:
        # Мало дат - показываем все
        ax.set_xticks(daily_counts.index)
        ax.set_xticklabels([d.strftime('%d.%m') for d in daily_counts.index], rotation=45, ha='right')
    elif n_dates <= 20:
        # Среднее количество - показываем каждую
        ax.set_xticks(daily_counts.index)
        ax.set_xticklabels([d.strftime('%d.%m') for d in daily_counts.index], rotation=45, ha='right', fontsize=9)
    elif n_dates <= 40:
        # Много дат - показываем каждую вторую
        tick_positions = daily_counts.index[::2]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([d.strftime('%d.%m') for d in tick_positions], rotation=45, ha='right', fontsize=8)
    else:
        # Очень много дат - показываем каждую 5-ю
        tick_positions = daily_counts.index[::5]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([d.strftime('%d.%m') for d in tick_positions], rotation=45, ha='right', fontsize=7)
    
    ax.set_xlabel('Дата (день.месяц)')
    ax.set_ylabel('Количество аномальных респондентов')
    ax.set_title('Количество аномальных респондентов по дням')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Сохранен график: {output_path}")


def plot_top_anomaly_brands(anomalies_reasons, output_path='output/plots/top_anomaly_brands.png'):
    """График топ-20 брендов по количеству аномалий"""
    if len(anomalies_reasons) == 0:
        print("  Нет данных для графика топ брендов")
        return
    
    # Убираем пустые BrandID
    anomalies_reasons = anomalies_reasons[anomalies_reasons['BrandID'].notna()]
    anomalies_reasons = anomalies_reasons[anomalies_reasons['BrandID'] != 'Unknown']
    
    if len(anomalies_reasons) == 0:
        print("  Нет валидных BrandID для графика")
        return
    
    brand_counts = anomalies_reasons.groupby('BrandID').size().sort_values(ascending=False).head(20)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    brand_counts.plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
    
    ax.set_xlabel('Brand ID')
    ax.set_ylabel('Количество аномалий')
    ax.set_title('Топ-20 брендов по количеству аномалий')
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Сохранен график: {output_path}")


def plot_anomaly_stats(anomalies_reasons, output_path='output/plots/anomaly_stats.png'):
    """Статистика аномалий: распределение по z-score и contribution"""
    if len(anomalies_reasons) == 0:
        return
    
    # Убираем пустые/бесконечные значения
    anomalies_reasons = anomalies_reasons.dropna(subset=['z_score', 'contribution'])
    anomalies_reasons = anomalies_reasons.replace([np.inf, -np.inf], np.nan).dropna()
    
    if len(anomalies_reasons) == 0:
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Гистограмма z-score
    axes[0].hist(anomalies_reasons['z_score'], bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    axes[0].set_xlabel('Z-score')
    axes[0].set_ylabel('Количество аномалий')
    axes[0].set_title('Распределение аномалий по z-score')
    axes[0].axvline(x=3, color='red', linestyle='--', label='Порог 3')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Гистограмма contribution
    axes[1].hist(anomalies_reasons['contribution'], bins=30, color='coral', alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Доля в бренде (contribution)')
    axes[1].set_ylabel('Количество аномалий')
    axes[1].set_title('Распределение аномалий по доле в бренде')
    axes[1].axvline(x=0.25, color='red', linestyle='--', label='Порог 25%')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Сохранен график: {output_path}")


def plot_removal_impact_by_day(anomalies_clean, df_original, output_path='output/plots/removal_impact_by_day.png'):
    """Влияние удаления по дням (читаемые подписи)"""
    if len(anomalies_clean) == 0:
        return
    
    # Убираем пустые даты
    anomalies_clean = anomalies_clean.dropna(subset=['researchdate'])
    df_original = df_original.dropna(subset=['researchdate', 'SubjectID'])
    
    removed_by_day = anomalies_clean.groupby('researchdate').size()
    total_by_day = df_original.groupby('researchdate')['SubjectID'].nunique()
    
    impact_df = pd.DataFrame({
        'removed': removed_by_day,
        'total': total_by_day
    }).fillna(0)
    
    impact_df['percentage'] = impact_df['removed'] / impact_df['total'] * 100
    impact_df = impact_df[impact_df['total'] > 0]
    impact_df = impact_df.sort_index()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Рисуем столбцы
    ax.bar(impact_df.index, impact_df['percentage'].values, color='teal', alpha=0.7, width=0.8)
    
    # Добавляем значения на столбцах (только если не слишком много дат)
    n_dates = len(impact_df)
    if n_dates <= 20:
        for i, (date, row) in enumerate(impact_df.iterrows()):
            ax.text(date, row['percentage'] + 0.5, f'{row["percentage"]:.1f}%', 
                   ha='center', va='bottom', fontsize=8, rotation=0)
    
    # Настройка подписей оси X
    if n_dates <= 10:
        ax.set_xticks(impact_df.index)
        ax.set_xticklabels([d.strftime('%d.%m') for d in impact_df.index], rotation=45, ha='right')
    elif n_dates <= 20:
        ax.set_xticks(impact_df.index)
        ax.set_xticklabels([d.strftime('%d.%m') for d in impact_df.index], rotation=45, ha='right', fontsize=9)
    elif n_dates <= 40:
        tick_positions = impact_df.index[::2]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([d.strftime('%d.%m') for d in tick_positions], rotation=45, ha='right', fontsize=8)
    else:
        tick_positions = impact_df.index[::5]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([d.strftime('%d.%m') for d in tick_positions], rotation=45, ha='right', fontsize=7)
    
    ax.set_xlabel('Дата (день.месяц)')
    ax.set_ylabel('Доля удаленных респондентов (%)')
    ax.set_title('Доля удаленных респондентов по дням')
    ax.set_ylim(0, max(impact_df['percentage'].max() * 1.1, 10))
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Сохранен график: {output_path}")


# ============ АНАЛИТИЧЕСКИЕ ФУНКЦИИ ============

def show_anomaly_queries(df_original, anomalies_clean, brand_delivery_col):
    """Показать поисковые запросы для аномального респондента"""
    if len(anomalies_clean) == 0:
        print("Нет аномалий для анализа запросов")
        return None
    
    # Берем первого аномального респондента
    first_anomaly = anomalies_clean.iloc[0]
    subject_id = first_anomaly['SubjectID']
    date = first_anomaly['researchdate']
    
    mask = (df_original['SubjectID'] == subject_id) & (df_original['researchdate'] == pd.to_datetime(date))
    queries = df_original[mask][['QueryText', 'Brand', 'ResourceName', 'Weight', brand_delivery_col]].copy()
    
    # Заменяем пустые значения на 'NaN' для читаемости
    queries = queries.fillna('NaN')
    
    print(f"\n=== Запросы респондента {subject_id} за {date} ===")
    print(f"Всего запросов: {len(queries)}")
    if len(queries) > 0:
        print(queries.to_string(index=False))
        
        # Форматируем дату для имени файла (убираем пробелы и двоеточия)
        date_str = pd.to_datetime(date).strftime('%Y-%m-%d')
        filename = f'output/queries_{subject_id}_{date_str}.csv'
        queries.to_csv(filename, index=False)
        print(f"Сохранено в {filename}")
    else:
        print("Нет запросов для отображения")
    
    return queries


def load_all_data():
    """Загружает все parquet файлы"""
    print("Поиск файлов данных...")
    
    month_files = glob.glob('month*.parquet')
    invalid_files = glob.glob('invalidResp*.parquet')
    all_files = month_files + invalid_files
    
    if not all_files:
        print("ОШИБКА: Не найдено файлов!")
        return None
    
    print(f"Найдено файлов: {len(all_files)}")
    for f in all_files:
        file_size = os.path.getsize(f) / (1024**2)
        print(f"  - {f} ({file_size:.1f} MB)")
    
    dfs = []
    for file in all_files:
        print(f"  Загрузка {file}...")
        try:
            df_temp = pd.read_parquet(file)
            dfs.append(df_temp)
            print(f"    Загружено строк: {len(df_temp)}")
        except Exception as e:
            print(f"    Ошибка: {e}")
    
    if not dfs:
        return None
    
    df = pd.concat(dfs, ignore_index=True)
    print(f"\nВсего загружено строк: {len(df)}")
    
    return df


def main():
    print("=" * 60)
    print("Алгоритм поиска аномальной активности респондентов SoS")
    print("=" * 60)
    
    # Загрузка данных
    print("\nЗагрузка данных...")
    df = load_all_data()
    
    if df is None or len(df) == 0:
        print("ОШИБКА: Нет данных!")
        return
    
    # Приводим даты к datetime
    if 'researchdate' in df.columns:
        df['researchdate'] = pd.to_datetime(df['researchdate'], errors='coerce')
        # Убираем строки с некорректными датами
        df = df.dropna(subset=['researchdate'])
    
    print(f"\nУникальных респондентов: {df['SubjectID'].nunique()}")
    print(f"Уникальных пар (респондент-день): {df[['SubjectID', 'researchdate']].drop_duplicates().shape[0]}")
    
    # Запуск детектора
    detector = SoSAnomalyDetector(df)
    anomalies_clean, anomalies_reasons = detector.run()
    
    # Сохранение результатов
    print("\nСохранение результатов...")
    anomalies_clean.to_csv('output/anomalies.csv', index=False)
    anomalies_reasons.to_csv('output/anomaly_reasons.csv', index=False)
    print(f"  Сохранены output/anomalies.csv ({len(anomalies_clean)} записей)")
    print(f"  Сохранены output/anomaly_reasons.csv ({len(anomalies_reasons)} записей)")
    
    # Очищенные данные
    if len(anomalies_clean) > 0:
        anomalies_set = set(zip(anomalies_clean['SubjectID'], anomalies_clean['researchdate']))
        df_cleaned = df[~df.apply(lambda row: (row['SubjectID'], row['researchdate']) in anomalies_set, axis=1)]
    else:
        df_cleaned = df.copy()
    
    # Обязательные графики
    print("\nГенерация обязательных графиков...")
    plot_total_ots_before_after(df, df_cleaned)
    
    category_col = 'CategoryNameDelivery' if 'CategoryNameDelivery' in df.columns else 'CategoryDelivery'
    plot_category_ots_change(df, df_cleaned, category_col)
    plot_daily_anomaly_count(anomalies_clean)
    
    # Дополнительные графики
    print("\nГенерация дополнительных графиков...")
    plot_top_anomaly_brands(anomalies_reasons)
    plot_anomaly_stats(anomalies_reasons)
    plot_removal_impact_by_day(anomalies_clean, df)
    
    # Показываем запросы
    show_anomaly_queries(df, anomalies_clean, category_col)
    
    print("\n" + "=" * 60)
    print("ГОТОВО! Результаты в папке output/")
    print("\nСодержимое output/:")
    for f in os.listdir('output'):
        if os.path.isfile(f'output/{f}'):
            size = os.path.getsize(f'output/{f}') / 1024
            print(f"  - {f} ({size:.1f} KB)")
    print("\nГрафики в output/plots/:")
    for f in os.listdir('output/plots'):
        print(f"  - {f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
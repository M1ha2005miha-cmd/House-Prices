from sklearn .model_selection import KFold, RandomizedSearchCV

from main import load_config, load_data, split_feature_types
from src.models import build_model


def main():
    """Подбирает гиперпараметры модели из блока tuning конфига слуйчайным поиском."""
    config = load_config('config.yaml')
    features, target, _ = load_data(config)
    num_cols, cat_cols, = split_feature_types(features)

    tuning = config['tuning']
    name = tuning['model']
    model = build_model(
        name, config['models'][name], num_cols, cat_cols,
        config['cv']['random_state'], config['preprocessing']['cat_encoder'],
    )
    param_distributions = {
        f'regressor__{key}': values for key, values in tuning['params'].items()
    }

    cv = KFold(n_splits=config['cv']['n_splits'], shuffle=True, random_state=config['cv']['random_state'])
    search = RandomizedSearchCV(
        model,
        param_distributions,
        n_iter=tuning['n_iter'],
        cv=cv,
        scoring='neg_root_mean_squared_error',
        random_state=config['cv']['random_state'],
        verbose=1,
    )
    search.fit(features, target)
    print(f'Best RMSE: {-search.best_score_:.4f}')
    print(f'Best params: {search.best_params_}')


if __name__ == '__main__':
    main()
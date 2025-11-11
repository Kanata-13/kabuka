import streamlit as st
import numpy as np
import pandas as pd
import datetime as datetime
import plotly.graph_objects as go

import sklearn.linear_model
import sklearn.model_selection
from PIL import Image
import yfinance as yf


st.title("AIで株価予測アプリ")
st.write("AIを使って、株価を予測してみよう。")

image = Image.open('stock_predict.png')

st.image(image,use_container_width=True)

st.write('※あくまでAIによる予測')
st.header("株価銘柄のティッカーシンボルを入力してください")
stock_name = st.text_input("例：AAPL,FB,SFTBY(大文字・小文字どちらでも可)","AAPL")

stock_name = stock_name.upper()
link = 'https://search.sbisec.co.jp/v2/popwin/info/stock/pop6040_usequity_list.html'
st.markdown(link)
st.write('ティッカーシンボルについてっは上のリンク（SBI証券）をご参照ください')

try:
    df_stock = yf.download(stock_name, '2021-01-05')
    df_stock.columns = df_stock.columns.droplevel(1)
    st.header(stock_name + "2021年1月5日から現在までの価格（USD）")
    st.write(df_stock)

    st.header(stock_name + "終値と14日間平均（USD）")
    df_stock['SMA'] = df_stock['Close'].rolling(window=14).mean()
    df_stock2 = df_stock[['Close','SMA']]
    st.line_chart(df_stock2)

    # 終値カラムを列挙（'Close' 単一か 'Close_<TICKER>' 複数）
    close_cols = [c for c in df_stock.columns if c == 'Close' or c.startswith('Close_')]
    for c in close_cols:
        if c == 'Close':
            sma_name = 'SMA'
        else:
            # 'Close_AAPL' -> 'SMA_AAPL'
            ticker = c.split('_', 1)[1]
            sma_name = f"SMA_{ticker}"
        df_stock[sma_name] = df_stock[c].rolling(window=14).mean()

    # プロット用に終値と SMA カラムを抽出
    plot_cols = [c for c in df_stock.columns if c == 'Close' or c.startswith('Close_') or c == 'SMA' or c.startswith('SMA_')]
    df_stock2 = df_stock[plot_cols]
    st.line_chart(df_stock2)


    st.header(stock_name + "値動き(USD)")
    df_stock['change'] = (((df_stock['Close'] - df_stock['Open'])) / (df_stock['Open']) * 100)
    st.line_chart(df_stock['change'].tail(100))

    flg = go.Figure(
        data = [go.Candlestick(
            x = df_stock.index,
            open = df_stock['Open'],
            high=df_stock['High'],
            low = df_stock['Low'],
            close = df_stock['Close'],
            increasing_line_color = 'green',
            decreasing_line_color = 'red',
        )]
    )
    st.header(stock_name + "キャンドルスティック")
    st.plotly_chart(flg,use_container_width=True)


    df_stock['lebel'] = df_stock['Close'].shift(-30)


    st.header(stock_name + '１か月を予測しよう(USD)')

    def stock_predict(df_stock):
        # ラベル列を作成
        df_stock['label'] = df_stock['Close'].shift(-30)
        df_stock = df_stock.dropna(subset=['label'])

        # 特徴量とラベルの準備
        X = np.array(df_stock.drop(['label', 'SMA'], axis=1))
        y = np.array(df_stock['label'])


        predict_data = X[-30:]
        X = X[:-30]
        y = y[:-30]

        # 学習と予測
        X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=0.2)
        model = sklearn.linear_model.LinearRegression()
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        forecast = model.predict(predict_data)

        # 結果表示
        st.write(f'正答率は {round(accuracy * 100, 1)}% です。')
        if accuracy > 0.75:
            st.write('信頼度:高')
        elif accuracy > 0.5:
            st.write('信頼度:中')
        else:
            st.write('信頼度:低')
        st.write('オレンジの線(Predict)が予測値です。')

        # 予測値を追加
        df_stock['Predict'] = np.nan
        last_date = df_stock.index[-1]
        for i, pred in enumerate(forecast):
            next_date = last_date + datetime.timedelta(days=i+1)
            df_stock.loc[next_date] = [np.nan] * (len(df_stock.columns) - 1) + [pred]

        # グラフ表示
        df_stock3 = df_stock[['Close', 'Predict']]
        st.line_chart(df_stock3)

    # ボタンで予測を実行
    if st.button('予測する'):
        stock_predict(df_stock)

except:
    st.error("エラーがおきているようです。")
st.write('Copyright ©2021 Tomoyuki Yoshikawa. ALL Rights Reserved.')



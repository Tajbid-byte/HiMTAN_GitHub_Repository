from tensorflow import keras
from tensorflow.keras import layers, regularizers
import tensorflow as tf

def conv_bn_relu(x, f, k, d=1):
    x = layers.Conv1D(f, k, padding='same', dilation_rate=d, use_bias=False, kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(0.0001))(x)
    return layers.Activation('relu')(layers.BatchNormalization()(x))

def se_block(x, ratio=8, name='se'):
    c = int(x.shape[-1])
    s = layers.GlobalAveragePooling1D(name=name + '_gap')(x)
    s = layers.Dense(max(c // ratio, 8), activation='relu', name=name + '_fc1')(s)
    s = layers.Dense(c, activation='sigmoid', name=name + '_fc2')(s)
    return layers.Multiply(name=name + '_mul')([x, layers.Reshape((1, c), name=name + '_rs')(s)])

def tcn_block(x, f, k=3, d=1, drop=0.1, name='tcn'):
    sc = x
    y = conv_bn_relu(x, f, k, d)
    y = layers.SpatialDropout1D(drop)(y)
    y = layers.Conv1D(f, k, padding='same', dilation_rate=d, use_bias=False, kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(0.0001))(y)
    y = layers.BatchNormalization()(y)
    if int(sc.shape[-1]) != f:
        sc = layers.BatchNormalization()(layers.Conv1D(f, 1, padding='same', use_bias=False)(sc))
    return layers.Activation('relu')(layers.Add()([sc, y]))

def cls_head(x, nc, d1=0.35, d2=0.2):
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    x = layers.Dropout(d1)(x)
    x = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.0001), name='embedding')(x)
    x = layers.Dropout(d2)(x)
    return layers.Dense(nc, activation='softmax', dtype='float32', name='prediction')(x)

def build_cnn1d(s, nc):
    i = keras.Input(s, name='input')
    x = layers.GaussianNoise(0.01)(i)
    x = conv_bn_relu(x, 64, 7)
    x = layers.MaxPooling1D(2)(x)
    x = conv_bn_relu(x, 128, 5)
    x = layers.MaxPooling1D(2)(x)
    x = conv_bn_relu(x, 128, 3)
    x = layers.SpatialDropout1D(0.15)(x)
    return keras.Model(i, cls_head(x, nc))

def build_bilstm(s, nc):
    i = keras.Input(s, name='input')
    x = layers.GaussianNoise(0.01)(i)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(48, return_sequences=True))(x)
    x = layers.LayerNormalization()(x)
    return keras.Model(i, cls_head(x, nc))

def build_cnn_bilstm(s, nc):
    i = keras.Input(s, name='input')
    x = layers.GaussianNoise(0.01)(i)
    x = conv_bn_relu(x, 64, 7)
    x = layers.MaxPooling1D(2)(x)
    x = conv_bn_relu(x, 128, 5)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
    x = layers.LayerNormalization()(x)
    return keras.Model(i, cls_head(x, nc))

def build_tcn(s, nc):
    i = keras.Input(s, name='input')
    x = layers.GaussianNoise(0.01)(i)
    x = conv_bn_relu(x, 64, 5)
    for d in [1, 2, 4, 8]:
        x = tcn_block(x, 128, 3, d, 0.1)
    return keras.Model(i, cls_head(x, nc))

def build_resnet1d(s, nc):
    i = keras.Input(s, name='input')
    x = layers.GaussianNoise(0.01)(i)
    x = conv_bn_relu(x, 64, 7)
    for k, f in enumerate([64, 64, 128, 128, 256]):
        sc = x
        y = conv_bn_relu(x, f, 3)
        y = layers.Conv1D(f, 3, padding='same', use_bias=False, kernel_initializer='he_normal', kernel_regularizer=regularizers.l2(0.0001))(y)
        y = layers.BatchNormalization()(y)
        if int(sc.shape[-1]) != f:
            sc = layers.BatchNormalization()(layers.Conv1D(f, 1, padding='same', use_bias=False)(sc))
        x = layers.Activation('relu')(layers.Add()([sc, y]))
        if k in [1, 3]:
            x = layers.MaxPooling1D(2)(x)
    return keras.Model(i, cls_head(x, nc))

def build_transformer1d(s, nc):
    i = keras.Input(s, name='input')
    x = layers.GaussianNoise(0.01)(i)
    x = conv_bn_relu(x, 128, 5)
    x = layers.MaxPooling1D(2)(x)
    x = conv_bn_relu(x, 128, 3)
    for _ in range(2):
        a = layers.MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.1)(x, x)
        x = layers.LayerNormalization()(layers.Add()([x, a]))
        f = layers.Dense(256, activation='relu')(x)
        f = layers.Dropout(0.1)(f)
        f = layers.Dense(128)(f)
        x = layers.LayerNormalization()(layers.Add()([x, f]))
    return keras.Model(i, cls_head(x, nc))

def build_himtan_v(s, nc, sag='sag', fusion='gate', se=True):
    i = keras.Input(s, name='input')
    x0 = layers.GaussianNoise(0.01, name='noise')(i)
    b3 = conv_bn_relu(x0, 64, 3)
    b5 = conv_bn_relu(x0, 64, 5)
    b7 = conv_bn_relu(x0, 64, 7)
    if sag == 'sag':
        g = layers.Concatenate(name='sag_cat')([layers.GlobalAveragePooling1D(name=f'sag_g{k}')(b) for k, b in zip((3, 5, 7), (b3, b5, b7))])
        g = layers.Dense(48, activation='relu', name='sag_fc1')(g)
        g = layers.Dense(3, activation='softmax', name='sag_score')(g)
        ws = [layers.Lambda(lambda t, j=j: tf.expand_dims(tf.expand_dims(t[:, j], 1), 2), name=f'sag_w{k}')(g) for j, k in enumerate((3, 5, 7))]
        x = layers.Add(name='sag_add')([layers.Multiply(name=f'sag_b{k}w')([b, w]) for k, b, w in zip((3, 5, 7), (b3, b5, b7), ws)])
    elif sag == 'uniform':
        x = layers.Average(name='uni_avg')([b3, b5, b7])
    else:
        x = layers.Concatenate(name='ms_concat')([b3, b5, b7])
        x = conv_bn_relu(x, 64, 1)
    x = layers.SpatialDropout1D(0.15, name='ms_drop')(x)
    x = conv_bn_relu(x, 128, 1)
    xt = xtr = None
    if fusion in ('gate', 'add', 'concat', 'tcn_only'):
        xt = x
        for d in [1, 2, 4, 8, 16]:
            xt = tcn_block(xt, 128, 3, d, 0.1, name=f'tcn_d{d}')
    if fusion in ('gate', 'add', 'concat', 'tr_only'):
        xtr = x
        for k in range(2):
            a = layers.MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.1, name=f'mha{k}')(xtr, xtr)
            xtr = layers.LayerNormalization(name=f'mha_ln{k}')(layers.Add()([xtr, a]))
            ff = layers.Dense(256, activation='relu', name=f'ff{k}_1')(xtr)
            ff = layers.Dropout(0.1, name=f'ff{k}_d')(ff)
            ff = layers.Dense(128, name=f'ff{k}_2')(ff)
            xtr = layers.LayerNormalization(name=f'ff_ln{k}')(layers.Add()([xtr, ff]))
    if fusion == 'gate':
        gv = layers.Dense(128, activation='sigmoid', name='gate_dense')(layers.Concatenate(name='gate_cat')([xt, xtr]))
        xf = layers.Add(name='gate_fuse')([layers.Multiply(name='gate_tcn')([xt, gv]), layers.Multiply(name='gate_trn')([xtr, layers.Lambda(lambda t: 1.0 - t, name='gate_inv')(gv)])])
    elif fusion == 'add':
        xf = layers.Add(name='plain_add')([xt, xtr])
    elif fusion == 'concat':
        xf = conv_bn_relu(layers.Concatenate(name='plain_cat')([xt, xtr]), 128, 1)
    elif fusion == 'tcn_only':
        xf = xt
    else:
        xf = xtr
    if se:
        xf = se_block(xf, 8, 'se_out')
    xf = layers.LayerNormalization(name='final_ln')(xf)
    return keras.Model(i, cls_head(xf, nc), name='HiMTAN_v')
BUILD = {'CNN1D': build_cnn1d, 'BiLSTM': build_bilstm, 'CNN_BiLSTM': build_cnn_bilstm, 'TCN': build_tcn, 'ResNet1D': build_resnet1d, 'Transformer1D': build_transformer1d, 'HiMTAN': lambda s, nc: build_himtan_v(s, nc)}
ABL = {'fusion_add': dict(fusion='add'), 'fusion_concat': dict(fusion='concat'), 'sag_uniform': dict(sag='uniform'), 'sag_concat': dict(sag='concat'), 'tcn_only': dict(fusion='tcn_only'), 'tr_only': dict(fusion='tr_only'), 'no_se': dict(se=False), 'no_deriv': dict(deriv=False)}

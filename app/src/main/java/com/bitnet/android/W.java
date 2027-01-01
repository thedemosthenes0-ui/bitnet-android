package com.bitnet.android;

import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Typeface;
import android.graphics.drawable.Drawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

/** Colours and small view builders shared by the screens. */
final class W {
    static final int BG = 0xFF0E0F11, PANEL = 0xFF17191D, RAISED = 0xFF1F2227, LINE = 0xFF2A2E35;
    static final int TEXT = 0xFFECEDEF, DIM = 0xFFA3A9B1, FAINT = 0xFF858C95, ACCENT = 0xFF7FB4FF, BAD = 0xFFFF8A80;
    static final int MATCH = -1, WRAP = -2;

    final Context c;
    private final float density;

    W(Context c) { this.c = c; density = c.getResources().getDisplayMetrics().density; }

    int dp(float v) { return Math.round(v * density); }

    Drawable round(int color, float r) { GradientDrawable g = new GradientDrawable(); g.setColor(color); g.setCornerRadius(dp(r)); return g; }

    Drawable outline(int color, int line, float r) { GradientDrawable g = (GradientDrawable) round(color, r); g.setStroke(dp(1), line); return g; }

    Drawable press(Drawable d, float r) { return new RippleDrawable(ColorStateList.valueOf(0x26FFFFFF), d, round(0xFFFFFFFF, r)); }

    TextView text(CharSequence s, float sp, int color) {
        TextView t = new TextView(c);
        t.setText(s);
        t.setTextSize(sp);
        t.setTextColor(color);
        return t;
    }

    TextView bold(CharSequence s, float sp, int color) { TextView t = text(s, sp, color); t.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL)); return t; }

    TextView line(TextView t) { t.setSingleLine(true); t.setEllipsize(TextUtils.TruncateAt.END); return t; }

    /** Text button, at least 48dp tall. */
    TextView button(String s, boolean primary, View.OnClickListener l) {
        TextView t = bold(s, 15, primary ? 0xFF0B1220 : TEXT);
        t.setGravity(Gravity.CENTER);
        t.setMinHeight(dp(48));
        t.setPadding(dp(18), dp(8), dp(18), dp(8));
        t.setBackground(press(primary ? round(ACCENT, 14) : round(RAISED, 14), 14));
        t.setOnClickListener(l);
        return t;
    }

    ImageView icon(int res, String label, int color, View.OnClickListener l) {
        ImageView v = new ImageView(c);
        v.setImageResource(res);
        v.setImageTintList(ColorStateList.valueOf(color));
        v.setScaleType(ImageView.ScaleType.CENTER);
        v.setContentDescription(label);
        v.setTooltipText(label);
        v.setBackground(press(null, 24));
        v.setOnClickListener(l);
        return v;
    }

    ImageView glyph(int res, int color) {
        ImageView v = new ImageView(c);
        v.setImageResource(res);
        v.setImageTintList(ColorStateList.valueOf(color));
        v.setImportantForAccessibility(View.IMPORTANT_FOR_ACCESSIBILITY_NO);
        return v;
    }

    LinearLayout col() { LinearLayout l = new LinearLayout(c); l.setOrientation(LinearLayout.VERTICAL); return l; }

    LinearLayout row() { LinearLayout l = new LinearLayout(c); l.setGravity(Gravity.CENTER_VERTICAL); return l; }

    LinearLayout.LayoutParams lp(int w, int h) { return new LinearLayout.LayoutParams(w, h); }

    LinearLayout.LayoutParams lp(int w, int h, float weight) { return new LinearLayout.LayoutParams(w, h, weight); }

    LinearLayout.LayoutParams lp(int w, int h, int l, int t, int r, int b) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(w, h);
        p.setMargins(dp(l), dp(t), dp(r), dp(b));
        return p;
    }
}

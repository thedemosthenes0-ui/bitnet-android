package com.bitnet.android;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.os.Looper;
import android.view.View;

import org.junit.After;
import org.junit.Before;
import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.Robolectric;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.Shadows;
import org.robolectric.android.controller.ActivityController;
import org.robolectric.annotation.Config;

import java.io.File;
import java.io.FileOutputStream;
import java.io.RandomAccessFile;
import java.lang.reflect.Field;
import java.lang.reflect.Method;

/** Renders every screen to app/build/screens/*.png, and checks chats survive a restart. */
@RunWith(RobolectricTestRunner.class)
@Config(qualifiers = "w400dp-h868dp-xxhdpi")
public class ScreensTest {
    private ActivityController<MainActivity> c;
    private MainActivity a;

    @Before public void up() throws Exception { RuntimeEnvironment.setFontScale(1f); }

    @After public void down() { if (c != null) c.pause().stop().destroy(); }

    private void model() throws Exception {
        Activity t = Robolectric.buildActivity(Activity.class).get();
        try (RandomAccessFile f = new RandomAccessFile(ModelStore.modelFile(t), "rw")) { f.setLength(ModelStore.MODEL_BYTES); }
        try (RandomAccessFile f = new RandomAccessFile(ModelStore.tokenizerFile(t), "rw")) { f.setLength(2000000); }
        for (File f : new File[]{ModelStore.configFile(t), ModelStore.tokenizerConfigFile(t)}) try (FileOutputStream o = new FileOutputStream(f)) { o.write(new byte[100]); }
    }

    private void launch() { c = Robolectric.buildActivity(MainActivity.class).setup(); a = c.get(); idle(); }

    private void idle() { for (int i = 0; i < 3; i++) Shadows.shadowOf(Looper.getMainLooper()).idle(); }

    private Object get(String n) throws Exception { Field f = MainActivity.class.getDeclaredField(n); f.setAccessible(true); return f.get(a); }

    private void set(String n, Object v) throws Exception { Field f = MainActivity.class.getDeclaredField(n); f.setAccessible(true); f.set(a, v); }

    private void call(String n) throws Exception { Method m = MainActivity.class.getDeclaredMethod(n); m.setAccessible(true); m.invoke(a); idle(); }

    private void state(String s) throws Exception {
        Thread.sleep(300);
        idle(); // the engine cannot start here
        for (Object o : get("state").getClass().getEnumConstants()) if (o.toString().equals(s)) set("state", o);
        call("refreshStatus");
    }

    private void shot(String name) throws Exception {
        idle();
        View v = a.getWindow().getDecorView();
        int wi = a.getResources().getDisplayMetrics().widthPixels, he = a.getResources().getDisplayMetrics().heightPixels;
        v.measure(View.MeasureSpec.makeMeasureSpec(wi, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(he, View.MeasureSpec.EXACTLY));
        v.layout(0, 0, wi, he);
        idle();
        Bitmap b = Bitmap.createBitmap(wi, he, Bitmap.Config.ARGB_8888);
        v.draw(new Canvas(b));
        File d = new File("build/screens");
        d.mkdirs();
        try (FileOutputStream o = new FileOutputStream(new File(d, name + ".png"))) { b.compress(Bitmap.CompressFormat.PNG, 90, o); }
    }

    static Chat sample() {
        Chat c = new Chat();
        Chat.Message u = new Chat.Message(true);
        u.text = "Look up the newest Python version and show me how to check mine.";
        Chat.Message m = new Chat.Message(false);
        Chat.Step s = new Chat.Step();
        s.tool = "web_search";
        s.args = "{\"query\": \"latest python version\"}";
        s.raw = "<tool name=\"web_search\">" + s.args + "</tool>";
        s.sites.add(new Chat.Site("Download Python", "https://www.python.org/downloads/", "The official home of the Python programming language."));
        s.sites.add(new Chat.Site("Status of Python versions", "https://devguide.python.org/versions/", "Lists which branches still get fixes."));
        s.result = "1. Download Python";
        m.steps.add(s);
        m.text = "The newest release is listed on [python.org](https://www.python.org/downloads/). To see **your** version:\n\n1. Open a terminal\n2. Run this command\n\n```bash\npython3 --version\n```\n\n### From inside a script\n\n- `sys.version` is the full text\n- `sys.version_info` is easier to compare\n\n| Call | Result |\n|---|---|\n| version_info.major | 3 |\n| version_info.minor | 13 |";
        m.tokens = 148;
        m.tokPerSec = 24.6;
        m.ttftMs = 900;
        c.messages.add(u);
        c.messages.add(m);
        return c;
    }

    private void open(Chat ch) throws Exception { set("chat", ch); call("render"); }

    @Test public void setup() throws Exception { launch(); shot("setup"); }

    @Test public void chats() throws Exception {
        model();
        launch();
        state("READY");
        shot("empty");
        Chat ch = sample();
        open(ch);
        shot("chat");
        ((java.util.List<Chat>) get("history")).add(ch);
        call("openDrawer");
        shot("drawer");
        call("openSettings");
        shot("settings");
        call("openSources");
        shot("sources");
        call("closeSheet");
        set("loadDone", 21);
        set("loadTotal", 50);
        open(new Chat());
        state("COMPILING");
        shot("preparing");
        set("failure", "BitNet stopped unexpectedly (code 139). Close other large apps and try again.");
        state("FAILED");
        shot("failed");
    }

    @Test @Config(qualifiers = "w360dp-h640dp-xhdpi") public void largeText() throws Exception {
        RuntimeEnvironment.setFontScale(1.5f);
        model();
        launch();
        state("READY");
        shot("large_empty");
        open(sample());
        shot("large_chat");
    }

    @Test @Config(qualifiers = "w868dp-h400dp-land-xxhdpi") public void landscape() throws Exception { model(); launch(); state("READY"); open(sample()); shot("landscape"); }

    @Test public void chatSurvivesRestart() throws Exception {
        Activity t = Robolectric.buildActivity(Activity.class).get();
        Chat ch = sample();
        ch.save(t.getFilesDir());
        java.util.List<Chat> l = Chat.loadAll(t.getFilesDir());
        assertEquals(1, l.size());
        assertEquals(ch.toJson().toString(), l.get(0).toJson().toString());
        assertEquals(2, l.get(0).sites().size());
        Chat.delete(t.getFilesDir(), ch.id);
        assertTrue(Chat.loadAll(t.getFilesDir()).isEmpty());
    }
}

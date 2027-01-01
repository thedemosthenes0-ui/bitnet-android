package com.bitnet.android;

import static org.junit.Assert.assertEquals;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.RobolectricTestRunner;

import java.util.List;

@RunWith(RobolectricTestRunner.class)
public class MdTest {
    private static String shape(String md) {
        StringBuilder s = new StringBuilder();
        for (Md.Block b : Md.parse(md)) s.append(b.type).append('[').append(b.label).append('|').append(b.text).append(']');
        return s.toString();
    }

    @Test public void blocks() {
        assertEquals("1[|Title]0[|one two]2[•|a]2[2.|b]3[|q]", shape("## Title\none\ntwo\n\n- a\n2. b\n> q"));
        assertEquals("4[python|if x:\n    y()]0[|end]", shape("```python\nif x:\n    y()\n```\nend"));
        assertEquals("an unfinished fence is code already", "4[|a]", shape("```\na"));
        assertEquals("5[|a   b\n11  2]", shape("| a | b |\n|---|---|\n| 11 | 2 |"));
        assertEquals("0[|a | b]", shape("a | b"));
        assertEquals("", shape("\n\n---\n"));
    }

    @Test public void inline() {
        assertEquals("bold, it, code, link, https://a.b/c.", Md.inline("**bold**, *it*, `code`, [link](https://x.y/z), https://a.b/c.").toString());
        assertEquals("2 * 3 * 4 and snake_case_name", Md.inline("2 * 3 * 4 and snake_case_name").toString());
        assertEquals("**open", Md.inline("**open").toString());
    }

    @Test public void searchResults() {
        Chat.Step s = new Chat.Step();
        String html = "<a rel=\"nofollow\" href=\"//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.com%2Fx&amp;rut=1\" class='result-link'>A &amp; B</a><td class='result-snippet'>some <b>text</b></td>";
        String r = Tools.parseDdg(s, html, Tools.LITE_LINK, Tools.LITE_SNIPPET);
        assertEquals("1. A & B\nhttps://a.com/x\nsome text", r.replaceAll(" +", " "));
        assertEquals("https://a.com/x", s.sites.get(0).url);
        List<Chat.Site> none = new Chat().sites();
        assertEquals(0, none.size());
    }
}
